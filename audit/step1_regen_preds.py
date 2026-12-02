"""Step 1 -- reconstruct Baseline 70% / Uncompressed 100% per-question predictions.

Only the Enhanced store's predictions were persisted in
``artifacts/<tag>/metrics_*__concise__7b.json`` (``_samples``, capped at 40 rows
per conversation). The audit needs all three stores for the same question set,
so this replays the *exact* saved reader (Qwen2.5-7B-Instruct 4-bit, greedy,
concise prompt, top_k=5, max_new_tokens=24) over the untouched store pickles.

Nothing under ``artifacts/`` is written: predictions land in the session folder.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

import audit_common as A

BENCH = A.BENCH
RT = A.RT
OUT = A.SESSION / "preds"
OUT.mkdir(parents=True, exist_ok=True)
QUERY_CACHE = A.SESSION / "query_vectors.json"


def path_for(bench: str, sid: str) -> Path:
    return OUT / f"preds_{bench}__{sid}.json"


def build_queries(samples: Dict[str, List[Any]]) -> Dict[str, np.ndarray]:
    """Query embeddings for every question, computed once and cached."""
    from memforest_runtime import Embedder

    cache: Dict[str, List[float]] = {}
    if QUERY_CACHE.exists():
        cache = json.loads(QUERY_CACHE.read_text(encoding="utf-8"))

    todo = [
        (bench, sample)
        for bench, group in samples.items()
        for sample in group
        if f"{bench}__{sample.sid}" not in cache
    ]
    if not todo:
        print(f"[queries] reusing {len(cache)} cached sample vectors", flush=True)
    else:
        embedder = Embedder(device="cuda")
        for bench, sample in todo:
            adapter = BENCH.ADAPTERS[bench]
            texts = [adapter.question(q) for q in sample.qa]
            vectors = embedder.encode(texts, is_query=True)
            cache[f"{bench}__{sample.sid}"] = vectors.tolist()
            print(f"[queries] {bench}__{sample.sid}: {len(texts)} questions", flush=True)
        embedder.unload()
        del embedder
        gc.collect()
        QUERY_CACHE.write_text(json.dumps(cache), encoding="utf-8")
        print(f"[queries] saved {len(cache)} sample vectors", flush=True)
    return {k: np.asarray(v, dtype=np.float32) for k, v in cache.items()}


def run(limit_samples: int = 0, force: bool = False) -> None:
    samples = A.build_samples()
    query_vectors = build_queries(samples)

    todo = []
    for bench, group in samples.items():
        for sample in group:
            if limit_samples and int(sample.sid) >= limit_samples:
                continue
            if path_for(bench, sample.sid).exists() and not force:
                continue
            todo.append((bench, sample))
    if not todo:
        print("[regen] everything already computed", flush=True)
        return

    total_prompts = sum(3 * len(s.qa) for _, s in todo)
    print(f"[regen] {len(todo)} samples, {total_prompts} reader prompts to generate", flush=True)

    from memforest_core import HybridRetriever, free_memory

    model, tokenizer = RT.load_llm_4bit(model_name=A.READER_MODEL)
    print(f"[regen] reader ready", flush=True)

    for bench, sample in todo:
        adapter = BENCH.ADAPTERS[bench]
        stores = A.load_stores("qwen35_4b_sft_dpo", bench, sample.sid)
        qvecs = query_vectors[f"{bench}__{sample.sid}"]
        fact_limit = BENCH.reader_fact_limit(adapter, -1)
        t0 = time.time()

        pending: List[Dict[str, Any]] = []
        prompts: List[str] = []
        for label in A.STORES:
            nodes = stores[label]
            if not nodes:
                continue
            retriever = HybridRetriever(nodes, mode=BENCH.STORE_MODE[label])
            hits_per_q: List[List[Dict[str, Any]]] = []
            for qa, qvec in zip(sample.qa, qvecs):
                question = adapter.question(qa)
                hits = retriever.search(question, qvec, top_k=A.TOP_K)
                hits_per_q.append(hits)
                memories = [
                    BENCH.reader_memory_text(h["node"], question, fact_limit)
                    for h in hits
                ]
                pending.append({"label": label, "qa": qa, "hits": hits})
                prompts.append(
                    BENCH.qa_prompt_for(
                        adapter, qa, memories, tokenizer, concise=True
                    )
                )
            free_memory(retriever)

        raws = RT.batched_generate(
            model, tokenizer, prompts,
            batch_size=A.READER_BATCH_SIZE, do_sample=False,
            max_new_tokens=BENCH.CONCISE_MAX_NEW_TOKENS,
            max_prompt_tokens=A.READER_MAX_PROMPT_TOKENS,
            token_budget=A.READER_TOKEN_BUDGET,
            progress_desc=f"{bench}__{sample.sid}",
        )

        rows: List[Dict[str, Any]] = []
        for item, raw in zip(pending, raws):
            scored = BENCH.score_qa(adapter, item["qa"], raw)
            rows.append(
                {
                    "store": item["label"],
                    "question": scored["question"],
                    "category": scored["category"],
                    "gold": scored["gold"],
                    "pred": scored["pred"],
                    "f1": scored["f1"],
                    "em": scored["em"],
                    "retrieved_point_ids": [h["node"].point_id for h in item["hits"]],
                }
            )

        A.dump_json(path_for(bench, sample.sid), rows)
        n_correct = sum(1 for r in rows if r["f1"] >= 1.0)
        print(
            f"[regen] {bench}__{sample.sid}: {len(rows)} preds, F1>=1.0: {n_correct} "
            f"({time.time() - t0:.0f}s)",
            flush=True,
        )
        del stores
        free_memory()

    RT.unload_llm(model, tokenizer)
    free_memory()
    print("[regen] done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit-samples", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    run(args.limit_samples, args.force)
