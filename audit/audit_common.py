"""Shared helpers for the False-Positive & Qualitative Grounding Audit.

Read-only with respect to the saved artifacts: this module never writes into
``artifacts/qwen35_4b_sft_dpo/`` or ``artifacts/full_paper/``. All audit output
goes to the session folder.
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

ROOT = Path(__file__).resolve().parent.parent
SESSION = ROOT / "audit" / "_work"
ARTIFACTS = ROOT / "artifacts"

sys.path.insert(0, str(ROOT))

# Importing the driver gives us the *exact* adapters, prompts, stores and
# scoring functions the saved run used -- no re-implementation drift.
BENCH = importlib.import_module("05_benchmark_all")
RT = BENCH.RT

# Reader configuration recovered from
# artifacts/qwen35_4b_sft_dpo_benchmarks.json -> reader
READER_MODEL = "Qwen/Qwen2.5-7B-Instruct"
READER_BATCH_SIZE = 6
READER_TOKEN_BUDGET = 4096
READER_MAX_PROMPT_TOKENS = 3072
TOP_K = 5

STORES = ["Uncompressed 100%", "Baseline MemForest 70%", "Enhanced MemForest 70%"]
SHORT = {
    "Uncompressed 100%": "uncompressed",
    "Baseline MemForest 70%": "baseline",
    "Enhanced MemForest 70%": "enhanced",
}


def build_samples(tag: str = "qwen35_4b_sft_dpo") -> Dict[str, List[Any]]:
    """Rebuild the LoCoMo (10) + LongMemEval (15) samples exactly as the run did."""
    manifest = json.loads((ARTIFACTS / tag / "manifest.json").read_text(encoding="utf-8"))
    out: Dict[str, List[Any]] = {}
    for name in ("locomo", "longmemeval"):
        adapter = BENCH.ADAPTERS[name]
        data = adapter.loader()
        indices = manifest["selections"][name]["selected_indices"]
        out[name] = [
            BENCH.build_sample(adapter, data[i], ordinal, None)
            for ordinal, i in enumerate(indices)
        ]
    return out


def store_paths(tag: str, bench: str, sid: str) -> Dict[str, Path]:
    return {label: ARTIFACTS / tag / f"store_{bench}__{sid}__{SHORT[label]}.pkl" for label in STORES}


def load_stores(tag: str, bench: str, sid: str) -> Dict[str, list]:
    return {
        label: BENCH._pickle_load(p)["nodes"]
        for label, p in store_paths(tag, bench, sid).items()
    }


def load_saved_samples(tag: str, bench: str, sid: str) -> List[Dict[str, Any]]:
    """The Enhanced-only per-question rows persisted by the run (capped at 40/conv)."""
    path = ARTIFACTS / tag / f"metrics_{bench}__{sid}__concise__7b.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8")).get("qa", {}).get("_samples", [])


def node_haystack(node: Any) -> str:
    """Everything a node exposes to the reader, lowercased (for grounding checks)."""
    from memforest_core import node_full_text

    parts = [node_full_text(node)]
    su = getattr(node, "state_updates", None)
    if isinstance(su, list):
        parts.extend(str(s) for s in su)
    return " ".join(parts).lower()


def dump_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
