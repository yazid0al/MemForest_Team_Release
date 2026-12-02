"""Stage 03 - Enhanced MemForest compression at 70%.

Pipeline for every cluster:

1. ``build_joint_clusters``            - official, imported verbatim
   (clustered on the dual ``0.5 * gist_vec + 0.5 * facts_vec`` representation)
2. ``select_best_pair_mst_enhanced``   - entity-aware Kruskal MST edge scoring
   ``0.85 * sim - 0.05 * degree_norm - 0.10 * entity_diff_ratio``
3. batched DPO LLM merge (``do_sample=False``) producing
   ``{"gist", "facts", "state_updates"}``
4. ``parse_and_guarantee_lossless``    - deterministic safeguard that re-attaches
   every unsuperseded entity/number that the model dropped or truncated
5. re-encode ``gist_vec`` / ``facts_vec`` and checkpoint after each conversation

Run
---
    python 03_compress_enhanced.py                # full run
    python 03_compress_enhanced.py --tag smoke --batch-size 4
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import memforest_runtime as RT  # noqa: E402
from memforest_core import (  # noqa: E402
    ARTIFACTS,
    RichMemoryNode,
    build_joint_clusters,
    compute_required_atoms,
    free_memory,
    parse_and_guarantee_lossless,
    select_best_pair_mst_enhanced,
    sentence_atoms,
    split_sentences,
    store_atom_coverage,
    target_keep_count,
)

CLUSTER_RATIO = 0.05        # paper "time_weight = 0.05"
SEMANTIC_TIME_ALPHA = 0.8   # paper "sim_threshold = 0.8"
TIME_WINDOW_SIZE = 5        # paper "max_size = 5"
KEEP_RATIO = 0.30           # 70% compression

# Each family merge emits a compact JSON object; the schema plus the per-parent
# budget keeps one forward pass generous without letting the model ramble.
ENHANCED_MERGE_MAX_TOKENS = 192


# --------------------------------------------------------------------------- #
# Merge driver
# --------------------------------------------------------------------------- #
def family_to_prompt(parents: Sequence[RichMemoryNode], tokenizer, max_tokens: int = 1500) -> str:
    """Budgeted prompt for one merge family (handles groups of 2..8 parents)."""
    for per_node in (300, 220, 160, 110, 80, 50):
        trimmed = [
            RichMemoryNode(
                point_id=n.point_id,
                user_id=n.user_id,
                text=n.text[:per_node],
                timestamp_text=n.timestamp_text,
                created_at=n.created_at,
                gist_vec=n.gist_vec,
                facts_vec=n.facts_vec,
            )
            for n in parents
        ]
        prompt = RT.render_chat_prompt(
            tokenizer, RT.LOSSless_SYSTEM_PROMPT, RT.build_structured_merge_prompt(trimmed)
        )
        if len(tokenizer(prompt, add_special_tokens=False)["input_ids"]) <= max_tokens:
            return prompt
    return prompt


def compress_clusters_enhanced(
    clusters: Dict[Any, List[RichMemoryNode]],
    keep_ratio: float,
    batch_size: int,
    vocab: set,
    embedder: RT.Embedder,
    model: Any,
    tokenizer: Any,
    progress_desc: str,
) -> Tuple[List[RichMemoryNode], List[Dict[str, Any]]]:
    """Entity-aware progressive merging of every cluster in one conversation.

    Each round selects, per cluster, the best entity-aware MST pair plus the rest
    of that pair's MST component (capped so it cannot overshoot the cluster's
    keep target).  All selected families across all clusters are then merged in a
    single left-padded batch, so roughly ``keep_ratio`` of the work is done per
    forward pass.
    """
    from tqdm import tqdm

    states: Dict[Any, Dict[str, Any]] = {}
    for cid, nodes in clusters.items():
        items = sorted(nodes, key=lambda n: (n.created_at, str(n.point_id)))
        states[cid] = {
            "items": items,
            "before": len(items),
            "target": target_keep_count(len(items), keep_ratio),
            "merges": [],
        }

    total_merges = sum(max(0, s["before"] - s["target"]) for s in states.values())
    active = [cid for cid, s in states.items() if len(s["items"]) > s["target"]]
    bar = tqdm(total=total_merges, desc=progress_desc, unit="merge")

    while active:
        jobs: List[Tuple[Any, List[int], List[RichMemoryNode]]] = []
        unsatisfied: List[Any] = []
        for cid in active:
            state = states[cid]
            items = state["items"]
            if len(items) <= state["target"]:
                continue
            entity_sets = [sentence_atoms(n.text, vocab) for n in items]
            pair = select_best_pair_mst_enhanced(items, entity_sets)
            if pair is None:
                state["target"] = len(items)
                continue
            max_family = max(2, len(items) - state["target"] + 1)
            family = _component_indices(items, pair)[: min(8, max_family)]
            family.sort(key=lambda i: (items[i].created_at, str(items[i].point_id)))
            if len(family) < 2:
                state["target"] = len(items)
                continue
            jobs.append((cid, family, [items[i] for i in family]))
            unsatisfied.append(cid)

        if not jobs:
            break

        for start in range(0, len(jobs), batch_size):
            chunk = jobs[start : start + batch_size]
            prompts = [family_to_prompt(parents, tokenizer) for _, _, parents in chunk]
            raws = RT.batched_generate(
                model, tokenizer, prompts, batch_size=len(prompts),
                do_sample=False, max_new_tokens=ENHANCED_MERGE_MAX_TOKENS,
            )
            for (cid, family, parents), raw in zip(chunk, raws):
                state = states[cid]
                required = compute_required_atoms(parents, vocab)["required_atoms"]
                parsed = parse_and_guarantee_lossless(raw, parents, vocab)

                # Independent verification of the lossless guarantee.
                merged_text = node_payload_text(parsed)
                missing = required - sentence_atoms(merged_text, vocab)
                if missing:
                    parsed["facts"].append(" ".join(sorted(missing)))
                    parsed["state_updates"].append(
                        "deterministic-safeguard: " + ", ".join(sorted(missing))
                    )

                newest = parents[-1]
                merged = RT.merge_nodes(parents, parsed, newest, embedder)
                state["merges"].append(
                    {
                        "cluster_id": cid,
                        "parents": len(parents),
                        "required_atoms": len(required),
                        "safeguard_recovered": len(parsed["recovered_tokens"]),
                        "deterministic_patched": len(missing),
                        "raw_json_parsed": parsed["raw_parsed"],
                    }
                )
                for pos in sorted(family, reverse=True):
                    state["items"].pop(pos)
                state["items"].append(merged)
                state["items"].sort(key=lambda n: (n.created_at, str(n.point_id)))
                bar.update(len(parents) - 1)
            free_memory()

        active = [cid for cid in active if len(states[cid]["items"]) > states[cid]["target"]]
    bar.close()

    final_nodes: List[RichMemoryNode] = []
    stats: List[Dict[str, Any]] = []
    for cid, state in states.items():
        final_nodes.extend(state["items"])
        stats.append(
            {
                "cluster_id": cid,
                "before": state["before"],
                "after": len(state["items"]),
                "target_keep": state["target"],
                "merged": state["before"] - len(state["items"]),
                "merge_families": len(state["merges"]),
                "max_family": max((m["parents"] for m in state["merges"]), default=0),
                "safeguard_recovered": sum(m["safeguard_recovered"] for m in state["merges"]),
                "deterministic_patched": sum(m["deterministic_patched"] for m in state["merges"]),
                "raw_json_parse_rate": (
                    sum(1 for m in state["merges"] if m["raw_json_parsed"]) / len(state["merges"])
                    if state["merges"]
                    else 1.0
                ),
            }
        )
    return final_nodes, stats


def node_payload_text(parsed: Dict[str, Any]) -> str:
    """Everything a parsed merge result makes visible to retrieval and reading."""
    return " ".join([parsed["gist"], *parsed["facts"], *parsed["state_updates"]])


def _component_indices(items: Sequence[RichMemoryNode], pair: Tuple[int, int]) -> List[int]:
    """All indices in the MST connected component that contains ``pair``."""
    from memforest_core import _kruskal_mst  # shared MST construction

    mst = _kruskal_mst(items)
    n = len(items)
    adjacency: Dict[int, List[int]] = defaultdict(list)
    for _, u, v in mst:
        adjacency[u].append(v)
        adjacency[v].append(u)

    seen = {pair[0]}
    stack = [pair[0]]
    while stack:
        node = stack.pop()
        for nxt in adjacency[node]:
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    if pair[1] not in seen:
        seen.add(pair[1])
    return sorted(seen)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--keep-ratio", type=float, default=KEEP_RATIO)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--adapter", type=str, default="")
    parser.add_argument(
        "--compressor",
        choices=["qwen25_3b_dpo", "qwen35_4b_sft_dpo"],
        default="qwen25_3b_dpo",
        help=(
            "merge model: the original Qwen2.5-3B + local DPO LoRA, or the "
            "Qwen3.5-4B MemForest SFT+DPO adapter (needs the transformers>=5 "
            "interpreter, e.g. .venv_qwen35)"
        ),
    )
    parser.add_argument("--indices", type=str, default="")
    parser.add_argument(
        "--compress-token-budget",
        type=int,
        default=0,
        help=(
            "padded tokens per merge batch (0 = runtime default). The Qwen3.5-4B "
            "compressor is heavier than the 3B model, so 16384 keeps peak VRAM "
            "under the 7.2 GB budget"
        ),
    )
    parser.add_argument("--max-clusters", type=int, default=0, help="smoke-test limit")
    args = parser.parse_args()

    RT.set_env()
    import torch

    if args.compress_token_budget:
        RT.COMPRESS_TOKEN_BUDGET = args.compress_token_budget

    suffix = f"_{args.tag}" if args.tag else ""
    uncompressed_path = ARTIFACTS / f"uncompressed_store{suffix}.pkl"
    adapter_path = Path(args.adapter) if args.adapter else ARTIFACTS / f"memforest_dpo_lora{suffix}"
    out_path = ARTIFACTS / f"enhanced_70{suffix}.pkl"

    if not uncompressed_path.exists():
        raise SystemExit(f"missing {uncompressed_path} (run 01_prepare_data.py first)")
    if args.compressor == "qwen25_3b_dpo" and not adapter_path.exists():
        raise SystemExit(f"missing LoRA adapter {adapter_path} (run 02_train_dpo.py first)")

    with open(uncompressed_path, "rb") as fh:
        blob = pickle.load(fh)
    stores: Dict[int, List[RichMemoryNode]] = blob["stores"]
    vocab: set = blob["meta"]["vocab"]
    indices = [int(x) for x in args.indices.split(",")] if args.indices else sorted(stores.keys())

    print("=" * 78)
    print(f"Stage 03 | Enhanced compression keep_ratio={args.keep_ratio}")
    print(f"  compressor : {args.compressor}")
    print(f"  adapter    : {adapter_path}")
    print(f"  indices    : {indices}")
    print(f"  vocab      : {len(vocab)} frozen entity tokens")
    print("=" * 78)

    embedder = RT.Embedder(device="cuda")
    if args.compressor == "qwen35_4b_sft_dpo":
        # The Qwen3.5 template emits a  thinking block unless thinking is
        # disabled; the merge task needs the JSON object directly.
        RT.CHAT_TEMPLATE_KWARGS["enable_thinking"] = False
        model, tokenizer = RT.load_llm_4bit(
            model_name=RT.COMPRESSOR_MODEL_NAME,
            adapter_path=RT.COMPRESSOR_ADAPTER_REPO,
            model_class=RT.COMPRESSOR_MODEL_CLASS,
            revision=RT.COMPRESSOR_REVISION,
            adapter_subfolder=RT.COMPRESSOR_ADAPTER_SUBFOLDER,
        )
        model_label = f"{RT.COMPRESSOR_MODEL_NAME} + {RT.COMPRESSOR_ADAPTER_SUBFOLDER} LoRA"
    else:
        model, tokenizer = RT.load_llm_4bit(adapter_path=str(adapter_path))
        model_label = f"{RT.LLM_MODEL_NAME} + LoRA"
    print(f"[model] {model_label} ready, VRAM {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    results: Dict[int, List[RichMemoryNode]] = {}
    stats: Dict[int, Any] = {}
    checkpoint_path = out_path
    started = time.time()

    for idx in indices:
        t0 = time.time()
        raw_nodes = stores[idx]
        nodes = RT.initialize_from_uncompressed(
            [
                RichMemoryNode(
                    point_id=n.point_id,
                    user_id=n.user_id,
                    text=n.text,
                    timestamp_text=n.timestamp_text,
                    created_at=n.created_at,
                    gist_vec=n.gist_vec,
                    facts_vec=n.facts_vec,
                    structured=dict(n.structured),
                    merge_count=n.merge_count,
                    turn_ids=list(n.turn_ids),
                )
                for n in raw_nodes
            ],
            embedder,
        )
        # Dual-vector clustering: the MST / k-means geometry sees gist + facts.
        for node in nodes:
            combined = 0.5 * np.asarray(node.gist_vec, np.float32) + 0.5 * np.asarray(node.facts_vec, np.float32)
            norm = float(np.linalg.norm(combined)) or 1.0
            node.cluster_vec = (combined / norm).astype(np.float32)

        clusters = build_joint_clusters(
            sample_nodes=nodes,
            cluster_ratio=CLUSTER_RATIO,
            semantic_time_alpha=SEMANTIC_TIME_ALPHA,
            time_window_size=TIME_WINDOW_SIZE,
            seed=42 + idx,
        )
        expected_after = sum(target_keep_count(len(c), args.keep_ratio) for c in clusters.values())
        print(
            f"[conv {idx}] nodes={len(nodes)} clusters={len(clusters)} "
            f"expected_after={expected_after} "
            f"target_compression={100 * (1 - expected_after / max(1, len(nodes))):.1f}%"
        )

        cluster_items = list(clusters.items())
        if args.max_clusters:
            clusters = dict(cluster_items[: args.max_clusters])

        merge_stats: List[Dict[str, Any]] = []
        final_nodes, merge_stats = compress_clusters_enhanced(
            clusters, args.keep_ratio, args.batch_size, vocab,
            embedder, model, tokenizer, progress_desc=f"conv{idx}-enhanced",
        )

        required_info = compute_required_atoms(nodes, vocab)
        coverage = store_atom_coverage(final_nodes, required_info["required_atoms"], vocab)
        actual_ratio = len(final_nodes) / max(1, len(nodes))

        results[idx] = final_nodes
        stats[idx] = {
            "nodes_before": len(nodes),
            "nodes_after": len(final_nodes),
            "clusters": len(clusters),
            "processed_clusters": len([s for s in merge_stats if s["before"]]),
            "expected_after": expected_after,
            "actual_ratio": actual_ratio,
            "merges": sum(s["merged"] for s in merge_stats),
            "merge_families": sum(s["merge_families"] for s in merge_stats),
            "avg_family_size": (
                sum(m for s in merge_stats for m in [s["max_family"]]) / max(1, len(merge_stats))
            ),
            "safeguard_recovered": sum(s["safeguard_recovered"] for s in merge_stats),
            "deterministic_patched": sum(s["deterministic_patched"] for s in merge_stats),
            "raw_json_parse_rate": (
                sum(s["raw_json_parse_rate"] * s["merge_families"] for s in merge_stats)
                / max(1, sum(s["merge_families"] for s in merge_stats))
            ),
            "atom_retention": coverage["retention"],
            "atom_missing": sorted(coverage["missing"])[:40],
            "n_required_atoms": required_info["n_required"],
            "seconds": round(time.time() - t0, 1),
        }
        print(
            f"[conv {idx}] enhanced: {len(nodes)} -> {len(final_nodes)} nodes "
            f"({100 * (1 - actual_ratio):.1f}% compressed), "
            f"atom retention {100 * coverage['retention']:.2f}%, "
            f"recovered {stats[idx]['safeguard_recovered']}, "
            f"patched {stats[idx]['deterministic_patched']}, "
            f"{time.time() - t0:.0f}s"
        )

        with open(checkpoint_path, "wb") as fh:
            pickle.dump(
                {
                    "meta": {
                        "indices": sorted(results.keys()),
                        "keep_ratio": args.keep_ratio,
                        "cluster_ratio": CLUSTER_RATIO,
                        "semantic_time_alpha": SEMANTIC_TIME_ALPHA,
                        "time_window_size": TIME_WINDOW_SIZE,
                        "adapter": str(adapter_path),
                        "compressor": args.compressor,
                        "vocab": vocab,
                        "created_at": datetime.now(timezone.utc).isoformat(),
                    },
                    "stores": results,
                    "stats": stats,
                },
                fh,
                protocol=4,
            )
        print(f"[save] checkpoint -> {checkpoint_path.name}")

    print(f"[done] stage 03 complete in {time.time() - started:.0f}s")
    print(f"  total: {sum(s['nodes_before'] for s in stats.values())} -> "
          f"{sum(s['nodes_after'] for s in stats.values())} nodes")

    RT.unload_llm(model, tokenizer)
    embedder.unload()
    free_memory()
    print(f"  VRAM now {torch.cuda.memory_allocated() / 1e6:.1f} MB")


if __name__ == "__main__":
    sys.exit(main())
