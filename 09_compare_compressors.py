"""Stage 09 - side-by-side compressor comparison.

Compares the two Enhanced compressors against the shared Baseline store, all
scored by the same fixed ``Qwen/Qwen2.5-7B-Instruct`` (4-bit) reader:

* ``Baseline MemForest 70%``            - official algorithm, unadapted base LLM
* ``Enhanced (Qwen2.5-3B DPO LoRA)``   - entity-aware MST + local DPO LoRA
* ``Enhanced (Qwen3.5-4B SFT+DPO)``    - entity-aware MST + the released
  ``Abdulmjeedk/Qwen3.5-4B-MemForest-SFT-DPO`` adapter

The Baseline and Uncompressed stores are reused byte-identically from the
``full_paper`` run, so only the Enhanced column changes.

Run
---
    python 09_compare_compressors.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"

BASELINE_REPORT = ARTIFACTS / "full_paper_benchmarks_7b_reader.json"
QWEN35_REPORT = ARTIFACTS / "qwen35_4b_sft_dpo_benchmarks.json"
OUT_JSON = ARTIFACTS / "qwen35_4b_sft_dpo_comparison.json"

BENCHMARKS = ["locomo", "longmemeval"]
TITLES = {"locomo": "LoCoMo", "longmemeval": "LongMemEval"}

COLUMNS = [
    ("Baseline 70%", "Baseline MemForest 70%"),
    ("Enhanced (Qwen2.5-3B DPO LoRA)", "Enhanced MemForest 70%"),
    ("Enhanced (Qwen3.5-4B SFT+DPO)", "Enhanced MemForest 70%"),
]


def _load(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _fmt(value: Optional[float], digits: int = 4) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def _cell(block: Dict[str, Any], label: str) -> Dict[str, Optional[float]]:
    ret = block.get("retention", {}).get(label, {})
    rtr = block.get("retrieval", {}).get(label, {})
    qa = block.get("qa", {}).get(label, {})
    return {
        "Retention": ret.get("retention"),
        "Recall@5": rtr.get("Recall@5"),
        "MRR@10": rtr.get("MRR@10"),
        "QA F1": qa.get("QA F1"),
        "EM": qa.get("ExactMatch"),
    }


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(out)


def main() -> int:
    base = _load(BASELINE_REPORT)
    new = _load(QWEN35_REPORT)

    rows: List[List[str]] = []
    payload: Dict[str, Any] = {"benchmarks": {}}

    for bench in BENCHMARKS:
        b_block = base["benchmarks"][bench]
        n_block = new["benchmarks"][bench]
        cells = [
            _cell(b_block, COLUMNS[0][1]),
            _cell(b_block, COLUMNS[1][1]),
            _cell(n_block, COLUMNS[2][1]),
        ]
        payload["benchmarks"][bench] = {
            "title": TITLES[bench],
            "columns": {name: cell for (name, _), cell in zip(COLUMNS, cells)},
        }
        for metric in ("Retention", "Recall@5", "MRR@10", "QA F1", "EM"):
            row = [TITLES[bench], metric]
            for cell in cells:
                value = cell[metric]
                row.append(f"{100 * value:.2f}%" if metric == "Retention" and value is not None else _fmt(value))
            rows.append(row)

    table = _table(
        ["Benchmark", "Metric", "Baseline 70%", "Enhanced (Qwen2.5-3B DPO LoRA)", "Enhanced (Qwen3.5-4B SFT+DPO)"],
        rows,
    )
    payload["table"] = table
    payload["sources"] = {"baseline_report": str(BASELINE_REPORT), "qwen35_report": str(QWEN35_REPORT)}

    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    print("=" * 96)
    print("COMPRESSOR COMPARISON | fixed Qwen2.5-7B-Instruct (4-bit) reader")
    print("=" * 96)
    print(table)
    print(f"\n[save] {OUT_JSON}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
