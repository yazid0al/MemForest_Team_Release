"""Stage 01 - data preparation, Baseline 70% compression and DPO pair mining.

Three jobs, all in one process to avoid re-loading the dataset, but with the
embedder unloaded before the LLM is loaded so only one model lives on the GPU at
a time:

1. Index conversations ``[0, 1, 2]`` of LoCoMo with
   ``BAAI/bge-large-en-v1.5`` and persist ``artifacts/uncompressed_store.pkl``.
2. Run the **official** 70% memory compression (``cluster_ratio=0.05``,
   ``semantic_time_alpha=0.8``, ``time_window_size=5``, ``keep_ratio=0.30``)
   using the authors' unmodified ``build_joint_clusters`` /
   ``target_keep_count`` / ``best_merge_pair_via_mst`` equivalents and the
   authors' unmodified summarisation prompt.  Result: ``artifacts/baseline_70.pkl``.
3. Mine ~350 DPO preference pairs where
   ``chosen``  = lossless structured JSON (100% of entities/numbers/dates kept)
   ``rejected``= the vague prose summary the current union prompt produces
   -> ``artifacts/dpo_train.jsonl``

Usage
-----
    python 01_prepare_data.py                       # full run, convs 0-2
    python 01_prepare_data.py --indices 0 --skim 60 --tag smoke
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------- #
# Imports that must happen after the environment is configured
# --------------------------------------------------------------------------- #
import memforest_runtime as RT  # noqa: E402
from memforest_core import (  # noqa: E402
    ARTIFACTS,
    OFFICIAL_EVAL_DIR,
    OFFICIAL_PROMPT_TEMPLATE,
    RichMemoryNode,
    build_entity_vocab,
    build_joint_clusters,
    compute_required_atoms,
    free_memory,
    select_best_pair_mst_baseline,
    select_best_pair_mst_enhanced,
    sentence_atoms,
    split_sentences,
    target_keep_count,
)
from memforest_core import compute_state_updates
from memforest_runtime import (
    build_turns,
    ensure_dataset,
    is_speaker_token,
    make_nodes,
    nonadversarial_qa,
    speaker_prefixes,
)

DEFAULT_INDICES = RT.DEFAULT_INDICES
CLUSTER_RATIO = 0.05        # paper "time_weight = 0.05"
SEMANTIC_TIME_ALPHA = 0.8   # paper "sim_threshold = 0.8"
TIME_WINDOW_SIZE = 5        # paper "max_size = 5"
KEEP_RATIO = 0.30           # authentic 70% compression
DPO_TARGET_PAIRS = 350

# The official prompt asks the summary to stay "within the combined length of the
# two original memories", so the generation budget tracks the two inputs instead
# of letting the model ramble (it never emits EOS on this prompt).
BASELINE_MERGE_MIN_TOKENS = 40
BASELINE_MERGE_MAX_TOKENS = 96

# DPO pair mining: every Enhanced merge step is a candidate preference pair, and
# `--dpo-pairs` samples down from that pool.  A candidate is only dropped when it
# carries no entity or number at all (nothing to preserve, nothing to lose).
MIN_DPO_ATOMS = 1
MIN_DPO_NUMBERS = 0
DPO_COMPLETION_TOKEN_BUDGET = 460
DPO_PROMPT_TOKEN_BUDGET = 448


def entity_sets_for(nodes: Sequence[RichMemoryNode], vocab: set) -> List[set]:
    return [sentence_atoms(n.text, vocab) for n in nodes]


# --------------------------------------------------------------------------- #
# Batched merge driver shared by Baseline and Enhanced
# --------------------------------------------------------------------------- #
MODEL = None
TOKENIZER = None
EMBEDDER: Optional[RT.Embedder] = None


def _summary_budget(tokenizer, jobs) -> int:
    """Token budget for one batch of baseline merges.

    Mirrors the official prompt's instruction that the summary stay within the
    combined length of the two inputs, clamped to a sane range.
    """
    largest = 0
    for _, _, _, older, newer in jobs:
        combined = len(tokenizer(older.text, add_special_tokens=False)["input_ids"])
        combined += len(tokenizer(newer.text, add_special_tokens=False)["input_ids"])
        largest = max(largest, combined)
    return max(BASELINE_MERGE_MIN_TOKENS, min(BASELINE_MERGE_MAX_TOKENS, largest))


def compress_clusters_batched(
    clusters: Dict[Any, List[RichMemoryNode]],
    keep_ratio: float,
    batch_size: int,
    vocab: set,
    embedder: RT.Embedder,
    model: Any,
    tokenizer: Any,
    progress_desc: str,
) -> Tuple[List[RichMemoryNode], List[Dict[str, Any]]]:
    """Official compression loop run across *all* clusters of one conversation.

    The authors parallelise clusters with a thread pool over API calls; here the
    independent clusters are folded into a single left-padded batch instead, so
    one GPU forward pass advances up to ``batch_size`` clusters at once.  The
    per-cluster control flow (target count, MST pair choice, replace-newer
    semantics) is unchanged.
    """
    from tqdm import tqdm

    states: Dict[Any, Dict[str, Any]] = {}
    for cid, nodes in clusters.items():
        items = sorted(nodes, key=lambda n: (n.created_at, str(n.point_id)))
        states[cid] = {
            "items": items,
            "before": len(items),
            "target": target_keep_count(len(items), keep_ratio),
            "merged": 0,
        }

    total_merges = sum(max(0, s["before"] - s["target"]) for s in states.values())
    active = [cid for cid, s in states.items() if len(s["items"]) > s["target"]]

    bar = tqdm(total=total_merges, desc=progress_desc, unit="merge")
    while active:
        jobs: List[Tuple[Any, int, int, RichMemoryNode, RichMemoryNode]] = []
        for cid in active[:batch_size]:
            state = states[cid]
            items = state["items"]
            pair = select_best_pair_mst_baseline(items)
            if pair is None:
                state["target"] = len(items)
                continue
            i, j = pair
            first, second = items[i], items[j]
            older, newer = (first, second) if first.created_at <= second.created_at else (second, first)
            jobs.append((cid, i, j, older, newer))

        if jobs:
            prompts = [RT.build_baseline_summary_prompt(older, newer) for _, _, _, older, newer in jobs]
            budget = _summary_budget(tokenizer, jobs)
            raws = RT.batched_generate(
                model, tokenizer, prompts, batch_size=len(prompts),
                do_sample=False, max_new_tokens=budget,
            )
            texts = [
                (raw or "").strip() or newer.text
                for raw, (_, _, _, _, newer) in zip(raws, jobs)
            ]
            vectors = embedder.encode(texts)
            for (cid, i, j, older, newer), text, vec in zip(jobs, texts, vectors):
                state = states[cid]
                # Official `merge_pair_with_retry`: identity comes from the newer node.
                merged = RichMemoryNode(
                    point_id=newer.point_id,
                    user_id=newer.user_id,
                    text=text,
                    timestamp_text=newer.timestamp_text,
                    created_at=newer.created_at,
                    gist_vec=vec,
                    facts_vec=vec.copy(),
                    structured={"gist": text, "facts": [text], "state_updates": []},
                    merge_count=newer.merge_count + older.merge_count + 1,
                    changed=True,
                    turn_ids=list(dict.fromkeys(newer.turn_ids + older.turn_ids)),
                )
                for pos in sorted((i, j), reverse=True):
                    state["items"].pop(pos)
                state["items"].append(merged)
                state["items"].sort(key=lambda n: (n.created_at, str(n.point_id)))
                state["merged"] += 1
                bar.update(1)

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
                "merged": state["merged"],
                "target_keep": state["target"],
            }
        )
    return final_nodes, stats


# --------------------------------------------------------------------------- #
# Deterministic lossless "chosen" construction for DPO
# --------------------------------------------------------------------------- #
def _token_len(tokenizer, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def _char_trim(text: str, limit: int) -> str:
    """Word-boundary character trim (keeps entities and dates intact)."""
    if len(text) <= limit:
        return text
    head = text[:limit].rsplit(" ", 1)[0]
    return head if head else text[:limit]


def build_lossless_chosen(
    parents: Sequence[RichMemoryNode],
    required_atoms: set,
    tokenizer,
    vocab: set,
    min_atoms: int = MIN_DPO_ATOMS,
    max_facts: int = 3,
    max_chars: int = 300,
) -> Optional[str]:
    """Build the DPO ``chosen`` completion, or ``None`` when the pair is unusable.

    A candidate is dropped only when its parent memories contain no entity or
    number at all - there is then nothing to preserve and nothing for the
    rejected summary to lose.

    For accepted pairs the completion is built by greedy max-coverage sentence
    selection over the parents, so:
      * ``facts`` are verbatim sentences with every entity/number/date intact,
      * ``gist`` is a coherent word-boundary-trimmed join of those sentences,
      * anything the character budget cut is re-attached as a compact atom list,
      * the final JSON is verified to contain 100% of the required atoms.
    """
    if len(required_atoms) < min_atoms:
        return None

    ordered = sorted(parents, key=lambda n: (n.created_at, str(n.point_id)))

    # Newest sentences first, deduplicated - they carry the authoritative values.
    candidates: List[str] = []
    seen: set = set()
    for node in reversed(ordered):
        for sentence in split_sentences(node.text):
            key = sentence.lower()
            if key in seen:
                continue
            seen.add(key)
            candidates.append(sentence)
    if not candidates:
        return None

    # Greedy max-coverage selection over the required atoms.  Sentences that
    # carry atoms are preferred; if none do, the newest sentences are used
    # verbatim so the completion is still a faithful splice of the parents.
    remaining = set(required_atoms)
    picked: List[str] = []
    while remaining:
        best_sentence = None
        best_gain = 0
        for sentence in candidates:
            atoms = sentence_atoms(sentence, vocab)
            if not atoms:
                continue
            gain = len(atoms & remaining)
            if gain > best_gain:
                best_gain = gain
                best_sentence = sentence
        if best_sentence is None:
            break
        picked.append(best_sentence)
        remaining -= sentence_atoms(best_sentence, vocab)
        candidates.remove(best_sentence)

    if not picked:
        picked = sorted(candidates, key=len, reverse=True)[:max_facts] or [ordered[-1].text]

    if not picked:
        return None

    facts = picked[:max_facts]
    # Teach the multi-fact schema: add the newest remaining sentences (they may be
    # atom-free context) while the character budget allows.
    for sentence in [s for s in candidates if s not in facts]:
        if len(facts) >= 2 or len(" ".join(facts + [sentence])) > max_chars:
            break
        facts.append(sentence)
    while len(facts) > 1 and len(" ".join(facts)) > max_chars:
        facts = facts[:-1]
    facts = [_char_trim(f, max_chars) for f in facts]

    def coverage_of(items: Sequence[str]) -> set:
        out: set = set()
        for item in items:
            out |= sentence_atoms(item, vocab)
        return out

    missing = required_atoms - coverage_of(facts)
    if missing:
        facts.append(" ".join(sorted(missing)))

    gist = _char_trim(" ".join(facts), max_chars) or ordered[-1].text
    state_updates = compute_state_updates(ordered, vocab)[:3]

    def render(g: str, f: List[str]) -> str:
        return json.dumps({"gist": g, "facts": f, "state_updates": state_updates}, ensure_ascii=False)

    text = render(gist, facts)
    # Keep the completion inside the DPOTrainer completion budget.
    while _token_len(tokenizer, text) > DPO_COMPLETION_TOKEN_BUDGET and len(facts) > 1:
        facts = facts[:-1]
        text = render(_char_trim(" ".join(facts), max_chars), facts)

    # Verify: a pair that still cannot be made lossless is dropped, not faked.
    if required_atoms - coverage_of([gist, *facts]):
        gist = _char_trim(" ".join([gist, *sorted(required_atoms - coverage_of([gist, *facts]))]), max_chars + 120)
        text = render(gist, facts)
        if required_atoms - coverage_of([gist, *facts]):
            return None
    if _token_len(tokenizer, text) > DPO_COMPLETION_TOKEN_BUDGET:
        return None
    return text


def click_trim(tokenizer, text: str, budget: int) -> str:
    """Token-budget trim that never leaves a half-word (which would corrupt a
    date or an entity in the retained text)."""
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= budget:
        return text
    trimmed = tokenizer.decode(ids[:budget], skip_special_tokens=True).strip()
    if trimmed and trimmed[-1].isalnum() and len(trimmed) < len(text) and text[len(trimmed)].isalnum():
        head = trimmed.rsplit(" ", 1)[0]
        if head:
            trimmed = head
    return trimmed


# --------------------------------------------------------------------------- #
# DPO pair mining
# --------------------------------------------------------------------------- #
def simulate_trajectory(
    cluster_nodes: Sequence[RichMemoryNode],
    vocab: set,
) -> List[Tuple[RichMemoryNode, RichMemoryNode]]:
    """Walk the Enhanced merge trajectory and record every merge pair.

    Merged nodes are created with a cheap synthetic gist (concatenation) so later
    steps are genuine multi-hop parent groups without paying for LLM inference.
    """
    items = sorted(cluster_nodes, key=lambda n: (n.created_at, str(n.point_id)))
    pairs: List[Tuple[RichMemoryNode, RichMemoryNode]] = []
    while len(items) > 1:
        entity_sets = entity_sets_for(items, vocab)
        pair = select_best_pair_mst_enhanced(items, entity_sets)
        if pair is None:
            break
        i, j = pair
        first, second = items[i], items[j]
        older, newer = (first, second) if first.created_at <= second.created_at else (second, first)
        pairs.append((older, newer))

        merged_text = f"{older.text} {newer.text}".strip()
        merged_text = _truncate_text(merged_text, 300)
        synthetic_vec = 0.5 * (np.asarray(older.gist_vec, np.float32) + np.asarray(newer.gist_vec, np.float32))
        merged_node = RichMemoryNode(
            point_id=newer.point_id,
            user_id=newer.user_id,
            text=merged_text,
            timestamp_text=newer.timestamp_text,
            created_at=newer.created_at,
            gist_vec=synthetic_vec,
            facts_vec=synthetic_vec.copy(),
            structured={"gist": merged_text, "facts": [merged_text], "state_updates": []},
            merge_count=newer.merge_count + older.merge_count + 1,
            changed=True,
            turn_ids=list(dict.fromkeys(newer.turn_ids + older.turn_ids)),
        )
        for pos in sorted((i, j), reverse=True):
            items.pop(pos)
        items.append(merged_node)
        items.sort(key=lambda n: (n.created_at, str(n.point_id)))
    return pairs


def _truncate_text(text: str, limit: int) -> str:
    """Character-budget truncation that never splits a word."""
    if len(text) <= limit:
        return text
    head = text[:limit].rsplit(" ", 1)[0]
    return head if head else text[:limit]


def build_dpo_prompt(parents: Sequence[RichMemoryNode], tokenizer, max_prompt_tokens: int = DPO_PROMPT_TOKEN_BUDGET) -> str:
    """Render the DPO prompt, shrinking parent texts until it fits the budget.

    ``max_prompt_tokens`` must stay identical for every pair, because a uniform
    prompt length is what makes ``max_length - max_prompt_length`` a valid
    completion budget in DPOTrainer.  Trimming always stops at a word boundary.
    """
    trimmed = list(parents)
    for limit in (160, 120, 90, 70, 55, 45, 35):
        trimmed = [
            RichMemoryNode(
                point_id=n.point_id,
                user_id=n.user_id,
                text=_truncate_text(n.text, limit),
                timestamp_text=n.timestamp_text,
                created_at=n.created_at,
                gist_vec=n.gist_vec,
                facts_vec=n.facts_vec,
            )
            for n in parents
        ]
        prompt = RT.build_dpo_pair_prompt(tokenizer, trimmed)
        if _token_len(tokenizer, prompt) <= max_prompt_tokens:
            return prompt
    return RT.build_dpo_pair_prompt(tokenizer, trimmed)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--indices", type=str, default=",".join(map(str, DEFAULT_INDICES)))
    parser.add_argument("--keep-ratio", type=float, default=KEEP_RATIO)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--skim", type=int, default=0, help="use only the first N turns (smoke test)")
    parser.add_argument("--tag", type=str, default="", help="suffix for artifact filenames")
    parser.add_argument("--skip-dpo", action="store_true")
    parser.add_argument(
        "--baseline-only-dpo",
        action="store_true",
        help="reuse an existing baseline_70 checkpoint and only re-mine the DPO pairs",
    )
    parser.add_argument(
        "--refresh-baseline",
        action="store_true",
        help="recompute the baseline store even when a checkpoint already exists",
    )
    parser.add_argument("--dpo-pairs", type=int, default=DPO_TARGET_PAIRS)
    parser.add_argument(
        "--dpo-max-per-cluster",
        type=int,
        default=0,
        help="cap sampled pairs per cluster (0 = no cap). Real clusters hold a few "
             "highly similar memories, so a cap keeps sampling diverse.",
    )
    args = parser.parse_args()

    RT.set_env()
    import torch

    global EMBEDDER, MODEL, TOKENIZER

    indices = [int(x) for x in args.indices.split(",") if x.strip() != ""]
    suffix = f"_{args.tag}" if args.tag else ""
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print(f"Stage 01 | indices={indices} keep_ratio={args.keep_ratio} skim={args.skim or 'none'}")
    print(f"official parity module: {OFFICIAL_EVAL_DIR}")
    print(f"prompt template is the official one: {OFFICIAL_PROMPT_TEMPLATE is RT.BASELINE_PROMPT_TEMPLATE}")
    print("=" * 78)

    data = ensure_dataset()
    samples = {idx: data[idx] for idx in indices}
    turns_by_idx = {idx: build_turns(sample, skim=args.skim or None) for idx, sample in samples.items()}
    for idx, turns in turns_by_idx.items():
        print(f"[data] conv {idx} ({samples[idx]['sample_id']}): {len(turns)} memory entries")

    # Entity vocabulary is deterministic and frozen now so every later stage uses
    # exactly the same atomisation.
    corpus = [t["text"] for turns in turns_by_idx.values() for t in turns]
    corpus += [q["question"] for s in samples.values() for q in nonadversarial_qa(s)]
    prefixes = speaker_prefixes(samples)
    vocab = {
        token
        for token in build_entity_vocab(corpus)
        if not is_speaker_token(token, prefixes)
    }
    print(f"[data] frozen entity vocabulary: {len(vocab)} tokens")

    # ------------------------------------------------------------------ #
    # 1. Uncompressed store
    # ------------------------------------------------------------------ #
    EMBEDDER = RT.Embedder(device="cuda")
    print(f"[embed] {RT.EMBED_MODEL_NAME} ready (dim={EMBEDDER.dim})")

    uncompressed: Dict[int, List[RichMemoryNode]] = {}
    for idx, turns in turns_by_idx.items():
        uncompressed[idx] = make_nodes(turns, idx, EMBEDDER)

    with open(ARTIFACTS / f"uncompressed_store{suffix}.pkl", "wb") as fh:
        pickle.dump(
            {
                "meta": {
                    "indices": indices,
                    "keep_ratio": args.keep_ratio,
                    "embedding_model": RT.EMBED_MODEL_NAME,
                    "skim": args.skim,
                    "vocab": vocab,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                },
                "stores": uncompressed,
            },
            fh,
            protocol=4,
        )
    total_nodes = sum(len(v) for v in uncompressed.values())
    print(f"[save] uncompressed_store{suffix}.pkl ({total_nodes} nodes, {len(vocab)} vocab atoms)")

    # Free the embedding model before the LLM claims the GPU.
    EMBEDDER.unload()
    EMBEDDER = None
    free_memory()

    # ------------------------------------------------------------------ #
    # 2. Baseline 70% compression (official algorithm + official prompt)
    # ------------------------------------------------------------------ #
    print("\n" + "-" * 78)
    print("2. Baseline MemForest 70% compression (official clustering + prompt)")
    print("-" * 78)

    MODEL, TOKENIZER = RT.load_llm_4bit()
    EMBEDDER = RT.Embedder(device="cuda")

    baseline_stores: Dict[int, List[RichMemoryNode]] = {}
    baseline_stats: Dict[int, Any] = {}
    baseline_clusters: Dict[int, Dict[int, List[RichMemoryNode]]] = {}
    baseline_path = ARTIFACTS / f"baseline_70{suffix}.pkl"
    started = time.time()

    reused = bool(baseline_stores)
    if args.baseline_only_dpo or (baseline_path.exists() and not args.refresh_baseline):
        if not baseline_path.exists():
            raise SystemExit(
                f"--baseline-only-dpo needs an existing {baseline_path.name}"
            )
        with open(baseline_path, "rb") as fh:
            existing = pickle.load(fh)
        baseline_stores = existing["stores"]
        baseline_stats = existing.get("stats", {})
        reused = True
        print(f"[reuse] {baseline_path.name} ({sum(len(v) for v in baseline_stores.values())} nodes)")

    if reused and not args.skip_dpo:
        # Clusters only feed DPO mining; rebuilding them costs embedding work but
        # no LLM calls, so the expensive summaries are not paid for twice.
        for idx in indices:
            baseline_clusters[idx] = build_joint_clusters(
                sample_nodes=uncompressed[idx],
                cluster_ratio=CLUSTER_RATIO,
                semantic_time_alpha=SEMANTIC_TIME_ALPHA,
                time_window_size=TIME_WINDOW_SIZE,
                seed=42 + idx,
            )
        print(f"[reuse] rebuilt clusters for {len(baseline_clusters)} conversations")

    for idx in [] if reused else indices:
        t0 = time.time()
        nodes = uncompressed[idx]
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
            f"compression={100 * (1 - expected_after / max(1, len(nodes))):.1f}%"
        )

        final_nodes: List[RichMemoryNode] = []
        all_stats: List[Dict[str, Any]] = []
        final_nodes, all_stats = compress_clusters_batched(
            clusters, args.keep_ratio, args.batch_size, vocab,
            EMBEDDER, MODEL, TOKENIZER, progress_desc=f"conv{idx}-baseline",
        )

        baseline_stores[idx] = final_nodes
        baseline_clusters[idx] = clusters
        baseline_stats[idx] = {
            "nodes_before": len(nodes),
            "nodes_after": len(final_nodes),
            "clusters": len(clusters),
            "expected_after": expected_after,
            "actual_ratio": len(final_nodes) / max(1, len(nodes)),
            "per_cluster": all_stats,
            "seconds": round(time.time() - t0, 1),
        }
        print(
            f"[conv {idx}] baseline: {len(nodes)} -> {len(final_nodes)} nodes "
            f"({100 * (1 - len(final_nodes) / max(1, len(nodes))):.1f}% compressed) "
            f"in {time.time() - t0:.0f}s"
        )
        with open(baseline_path, "wb") as fh:
            pickle.dump(
                {
                    "meta": {
                        "indices": list(baseline_stores.keys()),
                        "keep_ratio": args.keep_ratio,
                        "cluster_ratio": CLUSTER_RATIO,
                        "semantic_time_alpha": SEMANTIC_TIME_ALPHA,
                        "time_window_size": TIME_WINDOW_SIZE,
                        "skim": args.skim,
                        "vocab": vocab,
                    },
                    "stores": baseline_stores,
                    "stats": baseline_stats,
                },
                fh,
                protocol=4,
            )
        free_memory()

    if reused:
        print(f"[reuse] {baseline_path.name} kept as-is")
    else:
        print(f"[save] {baseline_path.name} (total {time.time() - started:.0f}s)")

    # ------------------------------------------------------------------ #
    # 3. DPO preference pairs
    # ------------------------------------------------------------------ #
    if not args.skip_dpo:
        print("\n" + "-" * 78)
        print("3. Mining DPO preference pairs")
        print("-" * 78)

        # Collect candidate merge pairs across all requested conversations.
        # For a real cluster the Enhanced pipeline merges a whole MST *family* in
        # one call, so a genuine candidate pair is (family head, newest member):
        # merging into the head is what the other members will later be folded
        # into.  Superimposing pairs from a singleton family is exactly the
        # confusion the preference data must remove.
        candidates: List[Tuple[int, Tuple[RichMemoryNode, RichMemoryNode], set]] = []
        for idx in indices:
            for cluster_nodes in baseline_clusters[idx].values():
                if len(cluster_nodes) < 2:
                    continue
                items = sorted(cluster_nodes, key=lambda n: (n.created_at, str(n.point_id)))
                family_pairs: List[Tuple[RichMemoryNode, RichMemoryNode]] = []
                entity_sets = [sentence_atoms(n.text, vocab) for n in items]
                pair = select_best_pair_mst_enhanced(items, entity_sets)
                if pair is not None:
                    head = min(pair, key=lambda i: (items[i].created_at, str(items[i].point_id)))
                    for other in range(len(items)):
                        if other == head:
                            continue
                        family_pairs.append((items[head], items[other]))
                # Plus the plain pairwise trajectory, which covers the multi-hop
                # merges deeper in the cluster.
                for older, newer in simulate_trajectory(cluster_nodes, vocab):
                    if not any(
                        {older.point_id, newer.point_id} == {a.point_id, b.point_id}
                        for a, b in family_pairs
                    ):
                        family_pairs.append((older, newer))
                if args.dpo_max_per_cluster:
                    family_pairs = family_pairs[: args.dpo_max_per_cluster]
                for older, newer in family_pairs:
                    required = compute_required_atoms([older, newer], vocab)["required_atoms"]
                    if len(required) < MIN_DPO_ATOMS:
                        continue  # nothing to preserve, nothing for the summary to lose
                    candidates.append((idx, (older, newer), required))
        print(f"[dpo] {len(candidates)} informative candidate merge steps available")
        if not candidates:
            print("[dpo] WARNING: no informative candidates - preference data will be empty")

        rng = random.Random(20240517)
        if len(candidates) > args.dpo_pairs:
            sampled = rng.sample(candidates, args.dpo_pairs)
        else:
            sampled = candidates
        sampled.sort(key=lambda item: (item[0], item[1][0].created_at))
        print(f"[dpo] sampled {len(sampled)} pairs from {len(candidates)} candidates")

        pairs_path = ARTIFACTS / f"dpo_train{suffix}.jsonl"
        written = 0
        skipped = 0
        batch_size = args.batch_size

        with open(pairs_path, "w", encoding="utf-8") as fh:
            # Pre-compute prompts/chosen for a batch, generate the rejected prose
            # with the *official* prompt so the negative class is exactly what the
            # current Baseline pipeline produces.
            for pos in range(0, len(sampled), batch_size):
                chunk = sampled[pos : pos + batch_size]
                prompts = [
                    build_dpo_prompt([older, newer], TOKENIZER)
                    for _, (older, newer), _ in chunk
                ]
                chosen_list = [
                    build_lossless_chosen([older, newer], required, TOKENIZER, vocab)
                    for _, (older, newer), required in chunk
                ]
                # Only pay for a rejected generation when the pair is usable.
                usable = [i for i, ch in enumerate(chosen_list) if ch is not None]
                if not usable:
                    skipped += len(chunk)
                    continue
                base_prompts = [
                    RT.build_baseline_summary_prompt(*chunk[i][1]) for i in usable
                ]
                rejected_raw = RT.batched_generate(
                    MODEL, TOKENIZER, base_prompts, batch_size=batch_size,
                    do_sample=False, max_new_tokens=96,
                    progress_desc=None,
                )
                for i, rej in zip(usable, rejected_raw):
                    rej = (rej or "").strip()
                    prompt, chosen = prompts[i], chosen_list[i]
                    if not rej or rej == chosen:
                        skipped += 1
                        continue
                    fh.write(json.dumps({"prompt": prompt, "chosen": chosen, "rejected": rej}, ensure_ascii=False) + "\n")
                skipped += len(chunk) - len(usable)
                fh.flush()
                written += len(chunk)
                if (pos // batch_size) % 10 == 0:
                    print(f"[dpo] {written}/{len(sampled)} processed", flush=True)
                free_memory()

        with open(pairs_path, "r", encoding="utf-8") as fh:
            final_count = sum(1 for _ in fh)
        print(f"[save] {pairs_path.name}: {final_count} preference pairs ({skipped} skipped)")

    # ------------------------------------------------------------------ #
    # Cleanup
    # ------------------------------------------------------------------ #
    EMBEDDER.unload()
    EMBEDDER = None
    RT.unload_llm(MODEL, TOKENIZER)
    MODEL = None
    TOKENIZER = None
    free_memory()
    print(f"\n[done] stage 01 complete. GPU allocated now: "
          f"{torch.cuda.memory_allocated() / 1e6:.1f} MB")


if __name__ == "__main__":
    sys.exit(main())
