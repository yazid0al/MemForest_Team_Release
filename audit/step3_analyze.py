"""Step 3 -- categorise error patterns and cross-check grounding.

Reads the regenerated + judged predictions and produces:

* per-store Token F1 / EM / semantic (LLM-judge) accuracy,
* Token-Overlap False Positives  (judge WRONG, 0.20 <= F1 < 1.0, EM == 0),
* Under-Scored True Positives    (judge CORRECT, F1 < 1.0),
* a grounding check that every flagged prediction is actually supported by the
  retrieved nodes from ``store_*__enhanced.pkl`` (no hallucinated merges).

Writes ``analysis.json`` into the session folder.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import audit_common as A

BENCH = A.BENCH
SESSION = A.SESSION
JUDGED = SESSION / "judged"

_WORD_RE = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    """a an and are as at be been but by did do does for from had has have how
    i in is it its me my of on or that the their them then there these this to
    was were what when where which who whom why will with you your no not
    information available""".split()
)


def content_tokens(text: str) -> List[str]:
    return [t for t in _WORD_RE.findall((text or "").lower()) if t not in _STOP]


def load_all() -> Dict[str, List[Dict[str, Any]]]:
    """{sample_key: [rows]} with judge labels merged in."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    for path in sorted(JUDGED.glob("judged_*.json")):
        key = path.stem.replace("judged_", "")
        out[key] = json.loads(path.read_text(encoding="utf-8"))
    return out


def grounding_for_sample(bench: str, sid: str, rows: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    """Map row index -> grounding verdict against the Enhanced store nodes."""
    stores = A.load_stores("qwen35_4b_sft_dpo", bench, sid)
    by_id = {n.point_id: n for n in stores["Enhanced MemForest 70%"]}
    haystacks = {pid: A.node_haystack(n) for pid, n in by_id.items()}

    verdicts: Dict[int, Dict[str, Any]] = {}
    for i, row in enumerate(rows):
        if row["store"] != "Enhanced MemForest 70%":
            continue
        pids = row.get("retrieved_point_ids") or []
        hay = " ".join(haystacks.get(p, "") for p in pids)
        toks = content_tokens(row["pred"])
        if not toks:
            verdicts[i] = {"grounded": True, "ratio": 1.0, "missing": [], "n_tokens": 0}
            continue
        missing = [t for t in toks if t not in hay]
        ratio = 1.0 - len(missing) / len(toks)
        verdicts[i] = {
            "grounded": ratio >= 0.8,
            "ratio": round(ratio, 3),
            "missing": missing,
            "n_tokens": len(toks),
        }
    return verdicts


def categorise(rows: List[Dict[str, Any]]) -> Dict[str, List[int]]:
    buckets: Dict[str, List[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        f1, em, judge = r["f1"], r["em"], r["judge"]
        if judge == "CORRECT" and f1 >= 1.0:
            buckets["true_positive"].append(i)
        elif judge == "CORRECT" and f1 < 1.0:
            buckets["under_scored_tp"].append(i)
        elif judge == "WRONG" and 0.20 <= f1 < 1.0 and em == 0:
            buckets["token_overlap_fp"].append(i)
        elif judge == "WRONG" and f1 >= 0.20:
            buckets["other_credit_fp"].append(i)
        else:
            buckets["hard_negative"].append(i)
    return buckets


def main() -> None:
    data = load_all()
    per_store: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"n": 0, "f1_sum": 0.0, "em_sum": 0.0, "correct": 0,
                 "token_overlap_fp": 0, "under_scored_tp": 0, "true_positive": 0,
                 "hard_negative": 0, "any_credit_fp": 0, "other_credit_fp": 0}
    )
    per_bench: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(
        lambda: defaultdict(lambda: {"n": 0, "f1_sum": 0.0, "correct": 0})
    )
    examples: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    grounding_summary: Dict[str, Any] = defaultdict(lambda: {"checked": 0, "grounded": 0, "ungrounded": []})

    for key, rows in data.items():
        bench, sid = key.split("__")
        ground = grounding_for_sample(bench, sid, rows)
        buckets = categorise(rows)
        for i, r in enumerate(rows):
            store = r["store"]
            agg = per_store[store]
            agg["n"] += 1
            agg["f1_sum"] += r["f1"]
            agg["em_sum"] += r["em"]
            agg["correct"] += 1 if r["judge"] == "CORRECT" else 0
            if r["judge"] == "WRONG" and r["f1"] > 0:
                agg["any_credit_fp"] += 1
            pb = per_bench[bench][store]
            pb["n"] += 1
            pb["f1_sum"] += r["f1"]
            pb["correct"] += 1 if r["judge"] == "CORRECT" else 0

        for bucket, idxs in buckets.items():
            for i in idxs:
                r = rows[i]
                per_store[r["store"]][bucket] += 1
                if bucket in ("token_overlap_fp", "under_scored_tp", "true_positive"):
                    g = ground.get(i, {})
                    examples[bucket].append(
                        {
                            "sample": key,
                            "store": r["store"],
                            "question": r["question"],
                            "gold": r["gold"],
                            "pred": r["pred"],
                            "f1": round(r["f1"], 4),
                            "em": r["em"],
                            "judge": r["judge"],
                            "grounded": g.get("grounded"),
                            "grounding_ratio": g.get("ratio"),
                            "missing_tokens": g.get("missing", []),
                        }
                    )
                    if bucket in ("token_overlap_fp", "under_scored_tp") and r["store"] == "Enhanced MemForest 70%":
                        gs = grounding_summary[bucket]
                        gs["checked"] += 1
                        if g.get("grounded"):
                            gs["grounded"] += 1
                        else:
                            gs["ungrounded"].append(
                                {"sample": key, "question": r["question"],
                                 "pred": r["pred"], "missing": g.get("missing", [])}
                            )

    # Finalise aggregates.
    summary: Dict[str, Any] = {}
    for store, agg in per_store.items():
        n = max(1, agg["n"])
        summary[store] = {
            "n": agg["n"],
            "token_f1": round(agg["f1_sum"] / n, 4),
            "em": round(agg["em_sum"] / n, 4),
            "semantic_accuracy": round(agg["correct"] / n, 4),
            "token_overlap_fp": agg["token_overlap_fp"],
            "token_overlap_fp_rate": round(agg["token_overlap_fp"] / n, 4),
            "any_credit_fp": agg["any_credit_fp"],
            "any_credit_fp_rate": round(agg["any_credit_fp"] / n, 4),
            "under_scored_tp": agg["under_scored_tp"],
            "under_scored_tp_rate": round(agg["under_scored_tp"] / n, 4),
            "true_positive": agg["true_positive"],
            "hard_negative": agg["hard_negative"],
        }

    bench_summary: Dict[str, Any] = {}
    for bench, stores in per_bench.items():
        bench_summary[bench] = {}
        for store, agg in stores.items():
            n = max(1, agg["n"])
            bench_summary[bench][store] = {
                "n": agg["n"],
                "token_f1": round(agg["f1_sum"] / n, 4),
                "semantic_accuracy": round(agg["correct"] / n, 4),
            }

    payload = {
        "per_store": summary,
        "per_benchmark": bench_summary,
        "grounding": {
            k: {"checked": v["checked"], "grounded": v["grounded"],
                "ungrounded": v["ungrounded"][:20]}
            for k, v in grounding_summary.items()
        },
        "examples": {k: v for k, v in examples.items()},
    }
    A.dump_json(SESSION / "analysis.json", payload)

    print("=== per-store summary ===")
    for store, s in summary.items():
        print(f"{store:26s} n={s['n']:4d} F1={s['token_f1']:.3f} EM={s['em']:.3f} "
              f"SemAcc={s['semantic_accuracy']:.3f} TO-FP={s['token_overlap_fp']} "
              f"({s['token_overlap_fp_rate']:.3f}) US-TP={s['under_scored_tp']}")
    print("=== grounding (Enhanced flagged cases) ===")
    for k, v in payload["grounding"].items():
        print(f"{k}: {v['grounded']}/{v['checked']} grounded")


if __name__ == "__main__":
    main()
