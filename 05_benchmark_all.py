"""Stage 05 - every official MemForest benchmark, three way comparison.

Benchmarks
----------
The official release reports four benchmarks (``official_repo/README.md``).  This
driver reproduces three of them under the same three-way comparison used by
stages 01-04:

============================  ========  =============================================
benchmark                     split     note
============================  ========  =============================================
LoCoMo                        ``0..9``  all 10 conversations, 1,540 non-adversarial QA
LongMemEval                   subset    15 stratified samples, ``seed=42``
PersonaMem                    subset    20 stratified samples, ``seed=42``
M3-Bench                      excluded  needs the ByteDance M3-Agent repo, video
                                        input, Qwen-Omni/vLLM and ``flash-attn``
============================  ========  =============================================

M3-Bench is a separate multimodal stack (multi-GB video checkpoints) and is out
of scope for this CPU/GPU pipeline; the exclusion is recorded in the manifest and
in ``README.md``.

The three stores compared per benchmark
---------------------------------------
* ``Uncompressed 100%``      - every dialogue turn as its own memory
* ``Baseline MemForest 70%`` - official ``build_joint_clusters`` /
  ``target_keep_count`` / baseline MST pair scoring + the official prompt
* ``Enhanced MemForest 70%`` - entity-aware MST + the DPO LoRA adapter +
  the deterministic lossless safeguard + ``DualVec + BM25 + AGPR`` retrieval

Zero-leakage rule: the LoRA adapter trained on LoCoMo conversations ``0,1,2`` is
**reused unchanged** for every conversation and benchmark, so conversations
``3..9``, LongMemEval and PersonaMem are all held out.

Memory safety (16 GB RAM / 8 GB VRAM)
-------------------------------------
* one phase at a time, one model family resident at a time
* per-sample incremental checkpoints (``artifacts/<tag>/``) so an interrupted run
  resumes instead of restarting
* ``gc.collect()`` + ``torch.cuda.empty_cache()`` after every sample

Run
---
    python 05_benchmark_all.py --tag full_paper --seed 42
    python 05_benchmark_all.py --tag smoke --smoke --skip-qa
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import pickle
import random
import re
import string
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

import memforest_runtime as RT  # noqa: E402
from memforest_core import (  # noqa: E402
    ARTIFACTS,
    HybridRetriever,
    RichMemoryNode,
    build_entity_vocab,
    build_joint_clusters,
    compute_required_atoms,
    free_memory,
    sentence_atoms,
    store_atom_coverage,
    target_keep_count,
)

# Reuse the already-validated stage 01 / 03 drivers instead of re-implementing
# them, so the compression control flow (target count, MST pair choice,
# replace-newer semantics, safeguard) is byte-identical to stages 01/03.
_prepare = importlib.import_module("01_prepare_data")
_enhanced = importlib.import_module("03_compress_enhanced")

# Same hyperparameters as the paper / stages 01 and 03.
CLUSTER_RATIO = 0.05        # paper "time_weight = 0.05"
SEMANTIC_TIME_ALPHA = 0.8   # paper "sim_threshold = 0.8"
TIME_WINDOW_SIZE = 5        # paper "max_size = 5"
KEEP_RATIO = 0.30           # 70% compression

STORE_ORDER = ["Uncompressed 100%", "Baseline MemForest 70%", "Enhanced MemForest 70%"]
STORE_MODE = {
    "Uncompressed 100%": "enhanced",
    "Baseline MemForest 70%": "baseline",
    "Enhanced MemForest 70%": "enhanced",
}

DATASET_DIR = ARTIFACTS / "datasets"
REAL_WORLD_DIR = Path(__file__).resolve().parent / "data" / "real_world_val"
HF_BASE = "https://huggingface.co/datasets/Celina-love-sweet/MemForest_data/resolve/main/dataset"

LONGMEMEVAL_URL = f"{HF_BASE}/longmemeval.json"
PERSONAMEM_URL = f"{HF_BASE}/personamem_32k.json"

# Official category order (``official_repo/Mem0/evaluation/generate_scores.py``).
LME_CATEGORY_ORDER = [
    "knowledge_update",
    "multi_session",
    "single_session_assistant",
    "single_session_preference",
    "single_session_user",
    "temporal_reasoning",
]
PM_CATEGORY_ORDER = [
    "recall_user_shared_facts",
    "recalling_facts_mentioned_by_the_user",
    "recalling_the_reasons_behind_previous_updates",
    "track_full_preference_evolution",
    "provide_preference_aligned_recommendations",
    "generalizing_to_new_scenarios",
    "suggest_new_ideas",
]
LOCOMO_CATEGORY_NAMES = {
    "1": "multi-hop",
    "2": "temporal",
    "3": "open-ended",
    "4": "single-hop",
}
# LongMemEval / PersonaMem category ids are already human-readable; the mapping
# only normalises the hyphen/underscore variants seen across exports.
LME_CATEGORY_NAMES = {c: c for c in [
    "knowledge_update", "multi_session", "single_session_assistant",
    "single_session_preference", "single_session_user", "temporal_reasoning",
]}
PM_CATEGORY_NAMES = {c: c for c in [
    "recall_user_shared_facts", "recalling_facts_mentioned_by_the_user",
    "recalling_the_reasons_behind_previous_updates",
    "track_full_preference_evolution",
    "provide_preference_aligned_recommendations",
    "generalizing_to_new_scenarios", "suggest_new_ideas",
]}
# Out-of-domain validation sets (stage 08).  QMSum queries are meeting-summary
# requests; MSC QA pairs are mined from user persona lines.
QMSUM_CATEGORY_ORDER = ["what", "how", "why", "when", "who", "where", "summary"]
MSC_CATEGORY_ORDER = [
    "occupation", "preferences", "hobbies_interests", "family",
    "possessions", "personal_detail", "location", "education",
]


# --------------------------------------------------------------------------- #
# Scoring (official metric family: set-based token F1 + exact match)
# --------------------------------------------------------------------------- #
def normalize_answer(text: str) -> str:
    text = (text or "").lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    return " ".join(text.split())


def f1_score(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision = same / len(pred_tokens)
    recall = same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def max_f1(prediction: str, references: Sequence[str]) -> float:
    return max((f1_score(prediction, ref) for ref in references), default=0.0)


def table_markdown(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(out)


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _load_report(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return _json_load(path)
    except (OSError, ValueError):
        return {}


def build_comparison_table(report: Dict[str, Any], bench_names: Sequence[str]) -> str:
    """Side-by-side ``Baseline 70%`` vs ``Enhanced 70%`` for the concise reader.

    The previous report is read from ``artifacts/<tag>_benchmarks.json`` so the
    two reader configurations can be compared without re-running anything.
    """
    previous = _load_report(ARTIFACTS / f"{report['config']['tag']}_benchmarks.json")

    rows: List[List[str]] = []
    for name in bench_names:
        adapter = ADAPTERS[name]
        metric = "OptionMatch" if adapter.multiple_choice else "QA F1"
        new_block = report["benchmarks"].get(name, {})
        old_block = (previous.get("benchmarks") or {}).get(name, {})
        for label in ("Baseline MemForest 70%", "Enhanced MemForest 70%"):
            new_qa = (new_block.get("qa") or {}).get(label, {})
            old_qa = (old_block.get("qa") or {}).get(label, {})
            new_val = new_qa.get(metric)
            old_val = old_qa.get(metric)
            delta = (
                f"{float(new_val) - float(old_val):+.4f}"
                if new_val is not None and old_val is not None
                else "n/a"
            )
            rows.append(
                [
                    adapter.title,
                    label,
                    _fmt(old_val),
                    _fmt(new_val),
                    delta,
                    _fmt(new_qa.get("ExactMatch")),
                ]
            )
    return table_markdown(
        [
            "Benchmark",
            "Memory store",
            "Previous reader (QA F1 / OptionMatch)",
            "Concise reader",
            "Delta",
            "Concise EM",
        ],
        rows,
    )


def build_reader_comparison_table(
    report: Dict[str, Any],
    previous: Dict[str, Any],
    bench_names: Sequence[str],
    old_label: str,
    new_label: str,
) -> str:
    """``3B Reader`` vs ``7B Reader`` across every benchmark and memory store.

    Retention / Recall@1/5/10 / MRR@10 are store properties, so they are copied
    from the previous report and asserted identical rather than re-measured; the
    QA columns are the ones the reader swap actually moves.
    """
    rows: List[List[str]] = []
    for name in bench_names:
        adapter = ADAPTERS[name]
        metric = "OptionMatch" if adapter.multiple_choice else "QA F1"
        new_block = report["benchmarks"].get(name, {})
        old_block = (previous.get("benchmarks") or {}).get(name, {})
        for label in STORE_ORDER:
            new_qa = (new_block.get("qa") or {}).get(label, {})
            old_qa = (old_block.get("qa") or {}).get(label, {})
            new_val = new_qa.get(metric)
            old_val = old_qa.get(metric)
            delta = (
                f"{float(new_val) - float(old_val):+.4f}"
                if new_val is not None and old_val is not None
                else "n/a"
            )
            new_ret = (new_block.get("retention") or {}).get(label, {})
            old_ret = (old_block.get("retention") or {}).get(label, {})
            new_rec = (new_block.get("retrieval") or {}).get(label, {})
            old_rec = (old_block.get("retrieval") or {}).get(label, {})
            rows.append(
                [
                    adapter.title,
                    label,
                    _fmt(old_val),
                    _fmt(new_val),
                    delta,
                    _fmt(old_qa.get("ExactMatch")),
                    _fmt(new_qa.get("ExactMatch")),
                    f"{100 * new_ret.get('retention', 0.0):.2f}%",
                    _fmt(new_rec.get("Recall@5")),
                    _fmt(new_rec.get("MRR@10")),
                ]
            )
    return table_markdown(
        [
            "Benchmark",
            "Memory store",
            f"{old_label} (QA F1 / OptionMatch)",
            f"{new_label} (QA F1 / OptionMatch)",
            "Delta",
            f"{old_label} EM",
            f"{new_label} EM",
            "Retention",
            "Recall@5",
            "MRR@10",
        ],
        rows,
    )


def build_state_updates_comparison_table(
    report: Dict[str, Any],
    previous: Dict[str, Any],
    bench_names: Sequence[str],
    old_label: str,
    new_label: str,
) -> str:
    """``7B Reader`` vs ``7B Reader + state_updates`` across every store.

    The two runs share the same reader, prompts and stores, so the only moving
    columns are the QA ones; Retention / Recall@5 / MRR@10 are copied from the
    previous report and asserted identical.
    """
    rows: List[List[str]] = []
    for name in bench_names:
        adapter = ADAPTERS[name]
        metric = "OptionMatch" if adapter.multiple_choice else "QA F1"
        new_block = report["benchmarks"].get(name, {})
        old_block = (previous.get("benchmarks") or {}).get(name, {})
        for label in STORE_ORDER:
            new_qa = (new_block.get("qa") or {}).get(label, {})
            old_qa = (old_block.get("qa") or {}).get(label, {})
            new_val = new_qa.get(metric)
            old_val = old_qa.get(metric)
            delta = (
                f"{float(new_val) - float(old_val):+.4f}"
                if new_val is not None and old_val is not None
                else "n/a"
            )
            new_ret = (new_block.get("retention") or {}).get(label, {})
            new_rec = (new_block.get("retrieval") or {}).get(label, {})
            rows.append(
                [
                    adapter.title,
                    label,
                    _fmt(old_val),
                    _fmt(new_val),
                    delta,
                    _fmt(old_qa.get("ExactMatch")),
                    _fmt(new_qa.get("ExactMatch")),
                    f"{100 * new_ret.get('retention', 0.0):.2f}%",
                    _fmt(new_rec.get("Recall@5")),
                    _fmt(new_rec.get("MRR@10")),
                ]
            )
    return table_markdown(
        [
            "Benchmark",
            "Memory store",
            f"{old_label} (QA F1 / OptionMatch)",
            f"{new_label} (QA F1 / OptionMatch)",
            "Delta",
            f"{old_label} EM",
            f"{new_label} EM",
            "Retention",
            "Recall@5",
            "MRR@10",
        ],
        rows,
    )


def build_state_updates_category_table(
    report: Dict[str, Any],
    previous: Dict[str, Any],
    bench_names: Sequence[str],
) -> str:
    """Per-category QA delta for the ``state_updates`` ablation.

    ``knowledge_update`` is the category the injection is meant to help, so the
    per-category view is reported alongside the aggregate table.
    """
    rows: List[List[str]] = []
    for name in bench_names:
        adapter = ADAPTERS[name]
        metric = "OptionMatch" if adapter.multiple_choice else "QA F1"
        new_block = report["benchmarks"].get(name, {})
        old_block = (previous.get("benchmarks") or {}).get(name, {})
        for label in STORE_ORDER:
            new_cats = ((new_block.get("qa") or {}).get(label) or {}).get("by_category", {})
            old_cats = ((old_block.get("qa") or {}).get(label) or {}).get("by_category", {})
            for cat in adapter.category_order:
                cat_label = adapter.category_label(cat)
                new_cell = new_cats.get(cat_label)
                old_cell = old_cats.get(cat_label)
                if not new_cell and not old_cell:
                    continue
                new_val = (new_cell or {}).get(metric)
                old_val = (old_cell or {}).get(metric)
                delta = (
                    f"{float(new_val) - float(old_val):+.4f}"
                    if new_val is not None and old_val is not None
                    else "n/a"
                )
                rows.append(
                    [
                        adapter.title,
                        label,
                        cat_label,
                        _fmt(old_val),
                        _fmt(new_val),
                        delta,
                        str((new_cell or {}).get("n", 0)),
                    ]
                )
    return table_markdown(
        ["Benchmark", "Memory store", "QA category", "Without state_updates", "With state_updates", "Delta", "n"],
        rows,
    )


# --------------------------------------------------------------------------- #
# Generic turn helpers
# --------------------------------------------------------------------------- #
def _ordered_session_keys(conversation: Dict[str, Any]) -> List[str]:
    keys = [
        k for k in conversation
        if k.startswith("session_") and not k.endswith("_date_time")
    ]
    return sorted(keys, key=lambda k: int(k.split("_")[1]))


def _turn_rows(
    conversation: Dict[str, Any],
    sample_id: str,
    skim: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Flatten any ``session_N`` conversation into one row per dialogue turn.

    Works for LoCoMo, LongMemEval and PersonaMem: all three use
    ``session_N`` + ``session_N_date_time`` + ``{"dia_id", "speaker", "text"}``.
    An unparseable/``"Unknown"`` session date collapses to ``datetime.min``
    (exactly what the official ``parse_memory_time`` returns), which simply makes
    the temporal features inert rather than crashing.
    """
    rows: List[Dict[str, Any]] = []
    for skey in _ordered_session_keys(conversation):
        raw_dt = conversation.get(f"{skey}_date_time", "") or ""
        created_at = RT.parse_session_datetime(raw_dt)
        session_no = int(skey.split("_")[1])
        for pos, turn in enumerate(conversation.get(skey) or []):
            text = (turn.get("text") or "").strip()
            if not text:
                continue
            rows.append(
                {
                    "dia_id": turn.get("dia_id") or f"D{session_no}:{pos + 1}",
                    "speaker": turn.get("speaker") or "",
                    "text": text,
                    "timestamp_text": raw_dt,
                    "created_at": created_at,
                    "session": session_no,
                    "sample_id": sample_id,
                }
            )
    rows.sort(key=lambda t: (t["created_at"], t["session"], str(t["dia_id"])))
    if skim:
        rows = rows[:skim]
    return rows


def build_nodes(
    turns: Sequence[Dict[str, Any]],
    user_id: str,
    embedder: "RT.Embedder",
) -> List[RichMemoryNode]:
    """One ``RichMemoryNode`` per dialogue turn, gist-embedded.

    Identical to ``memforest_runtime.make_nodes`` except that ``user_id`` is
    parameterised so it can carry a benchmark-qualified sample id.
    """
    vectors = embedder.encode([t["text"] for t in turns])
    nodes: List[RichMemoryNode] = []
    for turn, vec in zip(turns, vectors):
        nodes.append(
            RichMemoryNode(
                point_id=turn["dia_id"],
                user_id=user_id,
                text=turn["text"],
                timestamp_text=turn["timestamp_text"],
                created_at=turn["created_at"],
                gist_vec=vec,
                facts_vec=vec.copy(),
                structured={"gist": turn["text"], "facts": [turn["text"]], "state_updates": []},
                merge_count=0,
                changed=False,
                turn_ids=[turn["dia_id"]],
            )
        )
    return nodes


def evidence_ids(qa: dict) -> List[str]:
    """Evidence ids such as ``D1:3`` / ``D51:0`` (LoCoMo and LongMemEval share it)."""
    ids: List[str] = []
    for item in qa.get("evidence", []) or []:
        for token in re.findall(r"D\d+:\d+", str(item)):
            ids.append(token)
        if re.fullmatch(r"D\d+:\d+", str(item).strip()):
            ids.append(str(item).strip())
    return sorted(set(ids))


def record_text(node: RichMemoryNode) -> str:
    """Memory as the QA reader sees it (recording date prefixed)."""
    stamp = (node.timestamp_text or "").strip()
    body = node.summary_text()
    return f"Recorded {stamp}: {body}" if stamp else body


# --------------------------------------------------------------------------- #
# Query-focused reader context
# --------------------------------------------------------------------------- #
# The Enhanced store keeps up to ``MAX_FACTS`` (12) facts per node, and a merged
# node's fact list is a superset of its parents'.  Dumping all of them for the
# top-5 nodes pushed the LongMemEval reader prompt past the point where the 3B
# model answered the question, so the reader now sees the node's gist plus only
# the facts that lexically overlap the current question.
READER_FACTS_QA = 5      # LoCoMo / LongMemEval: top-5 query-relevant facts
READER_FACTS_MCQ = 3     # PersonaMem: top-3, so narrative persona cues stay clear

_WORD_RE = re.compile(r"[a-z0-9]+")
_READER_STOPWORDS = frozenset(
    """a an and are as at be been but by did do does for from had has have how
    i in is it its me my of on or that the their them then there these this to
    was were what when where which who whom why will with you your""".split()
)


def _reader_tokens(text: str) -> List[str]:
    return _WORD_RE.findall((text or "").lower())


def _reader_content_tokens(text: str) -> set:
    return {t for t in _reader_tokens(text) if t not in _READER_STOPWORDS}


def _fact_overlap(fact: str, query_tokens: set) -> float:
    """Query-relevance of one fact: |fact ∩ query| / sqrt(|fact|).

    The square-root denominator keeps a long fact from outranking a short one
    that carries the same number of query terms, without collapsing to a pure
    count (which would always prefer the longest fact).
    """
    tokens = _reader_content_tokens(fact)
    if not tokens:
        return 0.0
    return len(tokens & query_tokens) / math.sqrt(len(tokens))


def _rank_facts(facts: Sequence[str], query_tokens: set, limit: int) -> List[str]:
    """Top-``limit`` facts by lexical overlap, original order preserved.

    Ties fall back to the original order, so the selection is deterministic.
    """
    cleaned = [f.strip() for f in facts if isinstance(f, str) and f.strip()]
    if not cleaned or limit <= 0:
        return []
    scored = sorted(
        range(len(cleaned)),
        key=lambda i: (-_fact_overlap(cleaned[i], query_tokens), i),
    )
    chosen = sorted(scored[:limit])
    return [cleaned[i] for i in chosen]


# --------------------------------------------------------------------------- #
# Optional ``state_updates`` injection (reader-only ablation)
# --------------------------------------------------------------------------- #
# An ``Enhanced`` node's ``state_updates`` list mixes genuine semantic state
# transitions ("X: old -> new") with the lossless-recovery meta-logs the
# safeguard appends ("lossless-safeguard: recovered ...").  Only the former are
# useful to the reader, so the meta-logs are filtered out and at most
# ``READER_STATE_UPDATES`` entries are kept, ranked by query overlap.
READER_STATE_UPDATES = 2

_STATE_META_RE = re.compile(r"recovered|re-attached|safeguard", re.IGNORECASE)
_STATE_PLACEHOLDER_RE = re.compile(r"<[^>]*>")
_STATE_TIME_ONLY_RE = re.compile(r"^[\s\d:apm.,\-/TZ]+$", re.IGNORECASE)


def _is_genuine_state_update(entry: Any) -> bool:
    """True for a semantic state transition, False for a recovery meta-log.

    The lossless safeguard records every top-up it performs, so those entries
    ("lossless-safeguard: recovered ...", "... re-attached ...") are dropped.
    Placeholder templates ("<old value> -> <not updated>") and bare timestamps
    carry no state and are dropped too.
    """
    if not isinstance(entry, str):
        return False
    text = entry.strip()
    if not text or _STATE_META_RE.search(text):
        return False
    if _STATE_PLACEHOLDER_RE.search(text) or _STATE_TIME_ONLY_RE.match(text):
        return False
    return True


def _rank_state_updates(updates: Sequence[Any], query_tokens: set, limit: int) -> List[str]:
    """Top-``limit`` genuine state transitions, query overlap first, recency last.

    Ties fall back to the original (chronological) order, so the selection is
    deterministic; the last entry is the most recent transition.
    """
    cleaned = [u.strip() for u in updates if _is_genuine_state_update(u)]
    if not cleaned or limit <= 0:
        return []
    scored = sorted(
        range(len(cleaned)),
        key=lambda i: (-_fact_overlap(cleaned[i], query_tokens), -i),
    )
    chosen = sorted(scored[:limit])
    return [cleaned[i] for i in chosen]


def reader_memory_text(
    node: RichMemoryNode,
    question: str,
    max_facts: int,
    include_state_updates: bool = False,
) -> str:
    """One retrieved memory as the reader sees it: gist + query-relevant facts.

    The recording date is kept because LoCoMo/LongMemEval temporal questions
    resolve relative dates against it.  Baseline nodes carry a single fact that
    duplicates the gist, so this is a no-op for them.

    With ``include_state_updates`` an ``Enhanced`` node also exposes up to
    ``READER_STATE_UPDATES`` genuine state transitions between the gist and the
    key facts; Baseline nodes have no ``state_updates``, so they are unchanged.
    """
    stamp = (node.timestamp_text or "").strip()
    gist = (node.gist or node.text or "").strip()
    raw_facts = node.structured.get("facts")
    facts = raw_facts if isinstance(raw_facts, list) else []
    query_tokens = _reader_content_tokens(question)
    selected = _rank_facts(facts, query_tokens, max_facts)
    lowered = gist.lower()
    selected = [f for f in selected if f.lower() not in lowered]

    if not include_state_updates:
        body = gist
        if selected:
            body = f"{gist} | " + " | ".join(selected)
        return f"Recorded {stamp}: {body}" if stamp else body

    parts = [gist]
    updates = _rank_state_updates(node.state_updates, query_tokens, READER_STATE_UPDATES)
    if updates:
        parts.append("State Updates: " + "; ".join(updates))
    if selected:
        parts.append("Key Facts: " + " | ".join(selected))
    body = " | ".join(parts)
    return f"Recorded {stamp}: {body}" if stamp else body


# --------------------------------------------------------------------------- #
# Benchmark registry
# --------------------------------------------------------------------------- #
class BenchmarkAdapter:
    """Everything the driver needs to know about one paper benchmark."""

    def __init__(
        self,
        name: str,
        title: str,
        loader: Callable[[], List[dict]],
        sample_id: Callable[[dict, int], str],
        qa_rows: Callable[[dict], List[dict]],
        question: Callable[[dict], str],
        gold_answers: Callable[[dict], List[str]],
        correct_option: Optional[Callable[[dict], str]],
        category: Callable[[dict], str],
        category_order: Sequence[str],
        category_names: Optional[Dict[str, str]] = None,
        multiple_choice: bool = False,
        persona_style: bool = False,
    ) -> None:
        self.name = name
        self.title = title
        self.loader = loader
        self.sample_id = sample_id
        self.qa_rows = qa_rows
        self.question = question
        self.gold_answers = gold_answers
        self.correct_option = correct_option
        self.category = category
        self.category_order = list(category_order)
        self.category_names = dict(category_names or {})
        self.multiple_choice = multiple_choice
        self.persona_style = persona_style

    def category_label(self, raw: str) -> str:
        key = str(raw)
        if key in self.category_names:
            return self.category_names[key]
        # LongMemEval exports use hyphens ("temporal-reasoning") while the
        # official order uses underscores ("temporal_reasoning").
        return self.category_names.get(key.replace("-", "_"), key)


def _ensure_file(path: Path, url: str) -> Path:
    if path.exists() and path.stat().st_size > 0:
        return path
    import urllib.request

    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[data] downloading {url}\n       -> {path}", flush=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(url, timeout=600) as resp, open(tmp, "wb") as fh:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
    tmp.replace(path)
    print(f"[data] saved {path.name} ({path.stat().st_size / 1e6:.1f} MB)", flush=True)
    return path


def _json_list(path: Path) -> List[dict]:
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, dict):
        # Some exports wrap the list; pick the first list value.
        for value in data.values():
            if isinstance(value, list):
                return value
        raise SystemExit(f"{path}: no list payload found")
    return data


def load_locomo() -> List[dict]:
    return RT.ensure_dataset()


def load_longmemeval() -> List[dict]:
    return _json_list(_ensure_file(DATASET_DIR / "longmemeval.json", LONGMEMEVAL_URL))


def load_personamem() -> List[dict]:
    return _json_list(_ensure_file(DATASET_DIR / "personamem_32k.json", PERSONAMEM_URL))


def _load_real_world(filename: str) -> List[dict]:
    """Load a stage-08 out-of-domain set, failing loudly if it is missing."""
    path = REAL_WORLD_DIR / filename
    if not path.exists():
        raise SystemExit(
            f"{path} not found - run 08_prepare_real_world_data.py first"
        )
    return _json_list(path)


def load_qmsum() -> List[dict]:
    return _load_real_world("qmsum_25.json")


def load_msc() -> List[dict]:
    return _load_real_world("msc_40.json")


def _pm_option_text(qa: dict) -> str:
    """The selected option's text (for token-F1 comparability with free-text QA)."""
    label = str(qa.get("answer", "")).strip()
    options = qa.get("all_options") or {}
    if isinstance(options, dict):
        return str(options.get(label) or qa.get("answer_text") or "")
    return str(qa.get("answer_text") or "")


ADAPTERS: Dict[str, BenchmarkAdapter] = {
    "locomo": BenchmarkAdapter(
        name="locomo",
        title="LoCoMo",
        loader=load_locomo,
        sample_id=lambda item, i: str(i),
        qa_rows=lambda item: RT.nonadversarial_qa(item),
        question=lambda qa: str(qa.get("question", "")),
        gold_answers=lambda qa: [g for g in [str(qa.get("answer", ""))] if g],
        correct_option=None,
        category=lambda qa: str(qa.get("category", "")),
        category_order=["1", "2", "3", "4"],
        category_names=LOCOMO_CATEGORY_NAMES,
    ),
    "longmemeval": BenchmarkAdapter(
        name="longmemeval",
        title="LongMemEval",
        loader=load_longmemeval,
        sample_id=lambda item, i: str(item.get("question_id") or i),
        qa_rows=lambda item: list(item.get("qa") or []),
        question=lambda qa: str(qa.get("question", "")),
        gold_answers=lambda qa: [g for g in [str(qa.get("answer", ""))] if g],
        correct_option=None,
        category=lambda qa: str(qa.get("category", "")),
        category_order=LME_CATEGORY_ORDER,
        category_names=LME_CATEGORY_NAMES,
    ),
    "personamem": BenchmarkAdapter(
        name="personamem",
        title="PersonaMem",
        loader=load_personamem,
        # ``persona_id`` repeats across samples, so the dataset index is the only
        # stable unique key for checkpoint filenames.
        sample_id=lambda item, i: str(i),
        qa_rows=lambda item: list(item.get("qa") or []),
        question=lambda qa: str(qa.get("question", "")),
        gold_answers=lambda qa: [g for g in [_pm_option_text(qa)] if g],
        correct_option=lambda qa: str(qa.get("answer", "")).strip(),
        category=lambda qa: str(qa.get("category", "")),
        category_order=PM_CATEGORY_ORDER,
        category_names=PM_CATEGORY_NAMES,
        multiple_choice=True,
        persona_style=True,
    ),
    "qmsum": BenchmarkAdapter(
        name="qmsum",
        title="QMSum",
        loader=load_qmsum,
        sample_id=lambda item, i: str(item.get("sample_id") or i),
        qa_rows=lambda item: list(item.get("qa") or []),
        question=lambda qa: str(qa.get("question", "")),
        gold_answers=lambda qa: [g for g in [str(qa.get("answer", ""))] if g],
        correct_option=None,
        category=lambda qa: str(qa.get("category", "")),
        category_order=QMSUM_CATEGORY_ORDER,
        category_names={c: c for c in QMSUM_CATEGORY_ORDER},
    ),
    "msc": BenchmarkAdapter(
        name="msc",
        title="MSC",
        loader=load_msc,
        sample_id=lambda item, i: str(item.get("sample_id") or i),
        qa_rows=lambda item: list(item.get("qa") or []),
        question=lambda qa: str(qa.get("question", "")),
        gold_answers=lambda qa: [g for g in [str(qa.get("answer", ""))] if g],
        correct_option=None,
        category=lambda qa: str(qa.get("category", "")),
        category_order=MSC_CATEGORY_ORDER,
        category_names={c: c for c in MSC_CATEGORY_ORDER},
    ),
}


# --------------------------------------------------------------------------- #
# Deterministic stratified sample selection
# --------------------------------------------------------------------------- #
def stratified_select(
    items: Sequence[dict],
    key_fn: Callable[[dict], str],
    limit: int,
    seed: int,
) -> List[int]:
    """Proportional stratified sample, deterministic for a given ``seed``."""
    if limit <= 0 or limit >= len(items):
        return list(range(len(items)))

    strata: Dict[str, List[int]] = defaultdict(list)
    for i, item in enumerate(items):
        strata[str(key_fn(item))].append(i)

    names = sorted(strata)
    total = len(items)
    exact = {n: limit * len(strata[n]) / total for n in names}
    quotas = {n: int(math.floor(exact[n])) for n in names}
    remainder = limit - sum(quotas.values())
    for n in sorted(names, key=lambda n: (-(exact[n] - quotas[n]), n))[:remainder]:
        quotas[n] += 1

    rng = random.Random(seed)
    chosen: List[int] = []
    for n in names:
        pool = sorted(strata[n])
        take = min(quotas[n], len(pool))
        if take:
            chosen.extend(rng.sample(pool, take))
    chosen.sort()
    return chosen[:limit]


# --------------------------------------------------------------------------- #
# Sample assembly
# --------------------------------------------------------------------------- #
class Sample:
    __slots__ = ("bench", "sid", "ordinal", "turns", "qa", "title", "speakers")

    def __init__(
        self,
        bench: str,
        sid: str,
        ordinal: int,
        turns: List[dict],
        qa: List[dict],
        title: str,
        speakers: Optional[set] = None,
    ):
        self.bench = bench
        self.sid = sid
        self.ordinal = ordinal
        self.turns = turns
        self.qa = qa
        self.title = title
        self.speakers = speakers if speakers is not None else set()

    @property
    def key(self) -> str:
        return f"{self.bench}__{self.sid}"


def build_sample(adapter: BenchmarkAdapter, item: dict, ordinal: int, skim: Optional[int]) -> Sample:
    conversation = item["conversation"]
    sid = adapter.sample_id(item, ordinal)
    qa = adapter.qa_rows(item)
    turns = _turn_rows(conversation, sample_id=sid, skim=skim)

    speakers: set = set()
    for key in ("speaker_a", "speaker_b"):
        value = conversation.get(key)
        if isinstance(value, str) and value.strip():
            speakers.add(value.strip())
    for turn in turns:
        speaker = str(turn.get("speaker") or "")
        # LongMemEval speakers are opaque ids ("user_e47becba"); only keep
        # human-looking participant names as speaker names.
        if speaker and "_" not in speaker and speaker.lower() != "assistant":
            speakers.add(speaker)

    return Sample(adapter.name, sid, ordinal, turns, qa, f"{adapter.title} #{sid}", speakers)


# --------------------------------------------------------------------------- #
# Per-sample work
# --------------------------------------------------------------------------- #
def build_vocab(samples: Sequence[Sample], speakers: set) -> set:
    corpus: List[str] = []
    for sample in samples:
        corpus.extend(t["text"] for t in sample.turns)
        corpus.extend(str(q.get("question", "")) for q in sample.qa)
    prefixes = {name[:3].lower() for name in speakers if len(name) >= 3}
    vocab = {
        token for token in build_entity_vocab(corpus)
        if not RT.is_speaker_token(token, prefixes)
    }
    return vocab


def cluster_sample(
    nodes: Sequence[RichMemoryNode],
    ordinal: int,
    dual: bool,
) -> Dict[Any, List[RichMemoryNode]]:
    """Official clustering; ``dual`` switches to the Enhanced dual representation."""
    if dual:
        for node in nodes:
            combined = (
                0.5 * np.asarray(node.gist_vec, np.float32)
                + 0.5 * np.asarray(node.facts_vec, np.float32)
            )
            norm = float(np.linalg.norm(combined)) or 1.0
            node.cluster_vec = (combined / norm).astype(np.float32)
    return build_joint_clusters(
        sample_nodes=list(nodes),
        cluster_ratio=CLUSTER_RATIO,
        semantic_time_alpha=SEMANTIC_TIME_ALPHA,
        time_window_size=TIME_WINDOW_SIZE,
        seed=42 + ordinal,
    )


def retention_for(
    store: Sequence[RichMemoryNode],
    uncompressed: Sequence[RichMemoryNode],
    vocab: set,
) -> Dict[str, Any]:
    info = compute_required_atoms(uncompressed, vocab)
    coverage = store_atom_coverage(store, info["required_atoms"], vocab)
    return {
        "nodes": len(store),
        "n_required_atoms": info["n_required"],
        "n_all_atoms": info["n_all"],
        "n_superseded": info["n_superseded"],
        "n_retained": coverage["n_hit"],
        "retention": coverage["retention"],
        "missing": sorted(coverage["missing"])[:60],
    }


def gold_index_map(nodes: Sequence[RichMemoryNode], qa_rows: Sequence[dict]) -> Dict[int, set]:
    lookup: Dict[str, set] = defaultdict(set)
    for pos, node in enumerate(nodes):
        ids = set(node.turn_ids) if node.turn_ids else {str(node.point_id)}
        for dia in ids:
            lookup[dia].add(pos)
    mapping: Dict[int, set] = {}
    for qi, qa in enumerate(qa_rows):
        gold: set = set()
        for dia in evidence_ids(qa):
            gold |= lookup.get(dia, set())
        mapping[qi] = gold
    return mapping


def evaluate_retrieval(
    retriever: HybridRetriever,
    qa_rows: Sequence[dict],
    query_vectors: np.ndarray,
    gold_sets: Sequence[set],
    adapter: BenchmarkAdapter,
    top_k: int = 10,
) -> Dict[str, Any]:
    recalls = {1: 0.0, 5: 0.0, 10: 0.0}
    reciprocal = 0.0
    valid = 0
    per_category: Dict[str, Dict[str, float]] = defaultdict(
        lambda: {"n": 0, "r1": 0.0, "r5": 0.0, "r10": 0.0, "mrr": 0.0}
    )

    for qa, qvec, gold in zip(qa_rows, query_vectors, gold_sets):
        if not gold:
            continue
        valid += 1
        hits = retriever.search(adapter.question(qa), qvec, top_k=top_k)
        ranked = [h["index"] for h in hits]

        r1 = 1.0 if ranked[:1] and ranked[0] in gold else 0.0
        r5 = 1.0 if any(i in gold for i in ranked[:5]) else 0.0
        r10 = 1.0 if any(i in gold for i in ranked[:10]) else 0.0
        rr = 0.0
        for pos, idx in enumerate(ranked[:10], start=1):
            if idx in gold:
                rr = 1.0 / pos
                break

        recalls[1] += r1
        recalls[5] += r5
        recalls[10] += r10
        reciprocal += rr

        bucket = per_category[adapter.category(qa)]
        bucket["n"] += 1
        bucket["r1"] += r1
        bucket["r5"] += r5
        bucket["r10"] += r10
        bucket["mrr"] += rr

    denom = max(1, valid)
    return {
        "n_questions": valid,
        "Recall@1": recalls[1] / denom,
        "Recall@5": recalls[5] / denom,
        "Recall@10": recalls[10] / denom,
        "MRR@10": reciprocal / denom,
        "by_category": {
            adapter.category_label(cat): {
                "n": b["n"],
                "Recall@1": b["r1"] / max(1, b["n"]),
                "Recall@5": b["r5"] / max(1, b["n"]),
                "Recall@10": b["r10"] / max(1, b["n"]),
                "MRR@10": b["mrr"] / max(1, b["n"]),
            }
            for cat, b in sorted(per_category.items())
        },
    }


# --------------------------------------------------------------------------- #
# QA prompts
# --------------------------------------------------------------------------- #
def build_mcq_prompt(question: str, memories: Sequence[str], options: Dict[str, str]) -> str:
    joined = "\n".join(f"- {m}" for m in memories) if memories else "(no memories retrieved)"
    ordered = sorted(options.items())
    option_block = "\n".join(f"{label} {text}" for label, text in ordered)
    return (
        f"Memories about the user (each line starts with the date it was recorded):\n{joined}\n\n"
        f"The user says:\n{question}\n\n"
        "Which reply best fits what you know about this user?\n"
        f"{option_block}\n\n"
        "Rules:\n"
        "- Use only the memories above.\n"
        "- Reply with ONLY the option label, for example \"(c)\". No explanation.\n"
        "Answer:"
    )


def build_concise_qa_prompt(question: str, memories: Sequence[str]) -> str:
    """Strict concise QA prompt for LoCoMo / LongMemEval.

    The reader must emit the shortest exact answer, so the prompt forbids
    sentences, explanations and question restatement, and the caller caps
    generation at ``CONCISE_MAX_NEW_TOKENS`` with greedy decoding.
    """
    joined = "\n".join(f"- {m}" for m in memories) if memories else "(no memories retrieved)"
    return (
        f"Memories (each line starts with the date it was recorded):\n{joined}\n\n"
        f"Question: {question}\n\n"
        "Rules:\n"
        "- Use only the memories above. If the answer is not there, reply exactly "
        '"No information available".\n'
        "- For a when/how-long question, reply with the resolved date or duration, "
        'for example "7 May 2023" or "4 years". Convert relative words such as '
        '"yesterday", "last week" or "next month" using the recording date of the '
        "memory that contains them.\n"
        "- Output ONLY the shortest exact answer: 1 to 6 words maximum.\n"
        "- No full sentences, no explanations, no restating the question, no "
        "preamble, no quotes.\n"
        "Answer:"
    )


def build_concise_mcq_prompt(question: str, memories: Sequence[str], options: Dict[str, str]) -> str:
    """Strict option-only prompt for PersonaMem multiple-choice questions."""
    joined = "\n".join(f"- {m}" for m in memories) if memories else "(no memories retrieved)"
    ordered = sorted(options.items())
    option_block = "\n".join(f"{label} {text}" for label, text in ordered)
    return (
        f"Memories about the user (each line starts with the date it was recorded):\n{joined}\n\n"
        f"The user says:\n{question}\n\n"
        "Which reply best fits what you know about this user?\n"
        f"{option_block}\n\n"
        "Rules:\n"
        "- Use only the memories above.\n"
        "- Output ONLY the single option label that matches the user's persona, "
        'for example "(c)".\n'
        "- No explanation, no option text, no other words.\n"
        "Answer:"
    )


OPTION_RE = re.compile(r"\(([a-dA-D])\)")


def parse_option(prediction: str) -> Optional[str]:
    match = OPTION_RE.search(prediction or "")
    if match:
        return f"({match.group(1).lower()})"
    match = re.search(r"\b([a-dA-D])\b", prediction or "")
    if match:
        return f"({match.group(1).lower()})"
    return None


def qa_prompt_for(
    adapter: BenchmarkAdapter,
    qa: dict,
    memories: Sequence[str],
    tokenizer: Any,
    concise: bool = False,
) -> str:
    if adapter.multiple_choice:
        options = qa.get("all_options") or {}
        if isinstance(options, dict) and options:
            builder = build_concise_mcq_prompt if concise else build_mcq_prompt
            return RT.render_chat_prompt(
                tokenizer,
                RT.QA_SYSTEM_PROMPT,
                builder(adapter.question(qa), memories, options),
            )
    builder = build_concise_qa_prompt if concise else RT.build_qa_reader_prompt
    return RT.render_chat_prompt(
        tokenizer,
        RT.QA_SYSTEM_PROMPT,
        builder(adapter.question(qa), memories),
    )


# Reader generation settings.  The concise pass is deterministic (greedy) and
# capped so the 3B reader cannot ramble past a short answer.
CONCISE_MAX_NEW_TOKENS = 24       # LoCoMo / LongMemEval free-text answers
CONCISE_MAX_NEW_TOKENS_MCQ = 16   # PersonaMem option-only answers
LEGACY_MAX_NEW_TOKENS = 48        # original (non-concise) reader cap


def reader_generation_settings(adapter: BenchmarkAdapter, concise: bool) -> Dict[str, Any]:
    if not concise:
        return {"max_new_tokens": LEGACY_MAX_NEW_TOKENS, "do_sample": False}
    return {
        "max_new_tokens": CONCISE_MAX_NEW_TOKENS_MCQ if adapter.multiple_choice else CONCISE_MAX_NEW_TOKENS,
        "do_sample": False,
    }


def reader_prompt_family(adapter: BenchmarkAdapter, prompt_arg: str) -> str:
    """Resolve ``--reader-prompt`` to ``"concise"`` or ``"legacy"`` per benchmark.

    ``"auto"`` follows the ablation: the strict concise prompt wins on free-text
    QA (LoCoMo / LongMemEval) but hurts multiple-choice reasoning on PersonaMem,
    which keeps the legacy option-matching prompt.
    """
    if prompt_arg == "auto":
        return "legacy" if adapter.multiple_choice else "concise"
    return prompt_arg


def _reader_suffix(model_name: str) -> str:
    """Short, filesystem-safe tag for a reader model (``Qwen2.5-7B-Instruct`` -> ``7b``)."""
    tail = model_name.replace("\\", "/").rstrip("/").split("/")[-1]
    match = re.search(r"(\d+(?:\.\d+)?)\s*[bB](?![a-zA-Z])", tail)
    if match:
        return f"{match.group(1).rstrip('.').replace('.', '')}b"
    return re.sub(r"[^a-z0-9]+", "", tail.lower()) or "reader"


def reader_fact_limit(adapter: BenchmarkAdapter, override: int = -1) -> int:
    if override >= 0:
        return override
    return READER_FACTS_MCQ if adapter.multiple_choice else READER_FACTS_QA


def score_qa(adapter: BenchmarkAdapter, qa: dict, raw_answer: str) -> Dict[str, Any]:
    answer = (raw_answer or "").strip()
    if answer:
        answer = answer.splitlines()[0].strip()
    gold = adapter.gold_answers(qa)
    result: Dict[str, Any] = {
        "question": adapter.question(qa),
        "category": adapter.category(qa),
        "gold": gold[0] if gold else "",
        "pred": answer,
        "f1": max_f1(answer, gold) if gold else 0.0,
        "em": 1.0 if gold and normalize_answer(answer) == normalize_answer(gold[0]) else 0.0,
    }
    if adapter.multiple_choice and adapter.correct_option is not None:
        predicted = parse_option(answer)
        expected = adapter.correct_option(qa)
        result["pred_option"] = predicted or ""
        result["gold_option"] = expected
        result["option_match"] = 1.0 if predicted == expected else 0.0
    return result


# --------------------------------------------------------------------------- #
# Checkpointing helpers
# --------------------------------------------------------------------------- #
def _pickle_dump(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(payload, fh, protocol=4)
    tmp.replace(path)


def _pickle_load(path: Path) -> Any:
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _json_dump(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    tmp.replace(path)


def _json_load(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", type=str, default="full_paper")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--benchmarks", type=str, default="locomo,longmemeval,personamem")
    parser.add_argument("--locomo-limit", type=int, default=0, help="0 = all 10")
    parser.add_argument("--longmemeval-limit", type=int, default=15)
    parser.add_argument("--personamem-limit", type=int, default=20)
    parser.add_argument("--qmsum-limit", type=int, default=25)
    parser.add_argument("--msc-limit", type=int, default=40)
    parser.add_argument("--keep-ratio", type=float, default=KEEP_RATIO)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--compressor",
        choices=["qwen25_3b_dpo", "qwen35_4b_sft_dpo"],
        default="qwen25_3b_dpo",
        help=(
            "merge model for the Enhanced store: the original Qwen2.5-3B + local "
            "DPO LoRA, or the Qwen3.5-4B MemForest SFT+DPO adapter (requires the "
            "transformers>=5 interpreter, e.g. .venv_qwen35)"
        ),
    )
    parser.add_argument("--top-k", type=int, default=5, help="memories fed to the QA reader")
    parser.add_argument("--reader-batch-size", type=int, default=12)
    parser.add_argument(
        "--compress-token-budget",
        type=int,
        default=0,
        help=(
            "padded tokens per merge batch for the Enhanced store (0 = runtime "
            "default). The Qwen3.5-4B compressor is heavier than the 3B model, so "
            "16384 keeps peak VRAM under the 7.2 GB budget"
        ),
    )
    parser.add_argument("--skim", type=int, default=0, help="first N turns per sample (smoke)")
    parser.add_argument("--max-qa", type=int, default=0, help="cap QA rows per sample (smoke)")
    parser.add_argument("--skip-qa", action="store_true")
    parser.add_argument(
        "--reader-only",
        action="store_true",
        help=(
            "re-evaluate the reader only: reuse the saved stores, skip "
            "prepare/baseline/enhanced/retrieval, and write a separate report so "
            "the original one stays intact"
        ),
    )
    parser.add_argument(
        "--reader-model",
        type=str,
        default="",
        help=(
            "reader model for the QA phase (repo id or local directory); "
            "defaults to the 3B model. A repo id whose name matches a directory "
            "under models/ is loaded from there, otherwise it is downloaded and "
            "cached by Hugging Face"
        ),
    )
    parser.add_argument(
        "--reader-token-budget",
        type=int,
        default=8192,
        help=(
            "max padded tokens per reader batch; the 7B reader is capped at 4096 "
            "so a prefill cannot exceed the 8 GB VRAM budget"
        ),
    )
    parser.add_argument(
        "--reader-max-prompt-tokens",
        type=int,
        default=3072,
        help="prompt token cap before middle-out truncation (keeps the last 64 tokens)",
    )
    parser.add_argument(
        "--compare-against",
        type=str,
        default="",
        help=(
            "report filename under artifacts/ to diff the new reader against "
            "(default: the 3B concise-reader report, else the 3B legacy report)"
        ),
    )
    parser.add_argument(
        "--concise-reader",
        action="store_true",
        help="query-focused fact selection + strict concise prompts (implied by --reader-only)",
    )
    parser.add_argument(
        "--reader-facts",
        type=int,
        default=-1,
        help=(
            "override the per-node fact cap fed to the reader "
            "(-1 = per-benchmark default, 0 = no truncation)"
        ),
    )
    parser.add_argument(
        "--reader-prompt",
        choices=["legacy", "concise", "auto"],
        default=None,
        help=(
            "reader prompt family; 'auto' picks 'concise' for free-text QA "
            "(LoCoMo/LongMemEval) and 'legacy' for multiple-choice (PersonaMem). "
            "Defaults to 'auto' with --reader-only/--concise-reader and 'legacy' "
            "otherwise"
        ),
    )
    parser.add_argument(
        "--include-state-updates",
        action="store_true",
        help=(
            "reader-only ablation: inject up to 2 genuine state transitions from "
            "each Enhanced node's state_updates into the reader context "
            "(lossless-recovery meta-logs are filtered out); Baseline nodes are "
            "unchanged"
        ),
    )
    parser.add_argument(
        "--out",
        type=str,
        default="",
        help="report filename under artifacts/ (default <tag>_benchmarks.json)",
    )
    parser.add_argument("--refresh", action="store_true", help="ignore existing checkpoints")
    parser.add_argument(
        "--phases",
        type=str,
        default="prepare,baseline,enhanced,retrieval,qa,report",
        help="comma separated subset of phases to run",
    )
    parser.add_argument("--smoke", action="store_true", help="tiny end-to-end slice")
    args = parser.parse_args()

    if args.smoke:
        args.skim = args.skim or 60
        args.locomo_limit = args.locomo_limit or 1
        args.longmemeval_limit = min(args.longmemeval_limit, 1)
        args.personamem_limit = min(args.personamem_limit, 1)
        args.max_qa = args.max_qa or 4
        args.batch_size = min(args.batch_size, 4)

    out_explicit = bool(args.out)
    if args.reader_only:
        # Reader-only re-evaluation: the compressed stores are already on disk,
        # so nothing that could change Retention / Recall / MRR may run.
        args.concise_reader = True
        args.phases = "qa,report"
        args.refresh = True
        if not args.out:
            args.out = f"{args.tag}_benchmarks_concise_reader.json"
    elif args.include_state_updates:
        raise SystemExit(
            "--include-state-updates requires --reader-only: the compressed "
            "stores must not be rebuilt"
        )

    if args.concise_reader:
        args.reader_prompt = args.reader_prompt or "auto"
    else:
        args.reader_prompt = args.reader_prompt or "legacy"

    # A non-default reader model is a reader-only re-evaluation by definition:
    # the stores were built with the 3B model, so only the QA phase may re-run.
    reader_model = args.reader_model.strip()
    reader_is_default = not reader_model or reader_model == RT.LLM_MODEL_NAME
    if not reader_is_default and not args.reader_only:
        raise SystemExit(
            "--reader-model requires --reader-only: the compressed stores were "
            "built with the 3B model and must not be rebuilt"
        )
    reader_suffix = "" if reader_is_default else f"__{_reader_suffix(reader_model)}"
    if args.include_state_updates:
        # Keep the plain reader report intact and name the ablation after the
        # extra context it injects, e.g. full_paper_benchmarks_7b_state_updates.json.
        reader_suffix += "_su"
    if reader_suffix and not out_explicit and args.out.endswith("_concise_reader.json"):
        # Keep the 3B concise-reader report intact and name the new one after the
        # reader that produced it, e.g. full_paper_benchmarks_7b_reader.json.
        args.out = (
            args.out[: -len("_concise_reader.json")]
            + f"_{_reader_suffix(reader_model)}_reader.json"
        )
    if args.include_state_updates and not out_explicit:
        # ..._7b_reader.json -> ..._7b_state_updates.json
        args.out = args.out.replace("_reader.json", "_state_updates.json")

    RT.set_env()
    import torch

    if args.compress_token_budget:
        RT.COMPRESS_TOKEN_BUDGET = args.compress_token_budget

    phases = [p.strip() for p in args.phases.split(",") if p.strip()]
    bench_names = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    for name in bench_names:
        if name not in ADAPTERS:
            raise SystemExit(f"unknown benchmark {name!r} (have {sorted(ADAPTERS)})")

    workdir = ARTIFACTS / args.tag
    workdir.mkdir(parents=True, exist_ok=True)
    out_path = ARTIFACTS / (args.out or f"{args.tag}_benchmarks.json")
    manifest_path = workdir / "manifest.json"

    limits = {
        "locomo": args.locomo_limit,
        "longmemeval": args.longmemeval_limit,
        "personamem": args.personamem_limit,
        "qmsum": args.qmsum_limit,
        "msc": args.msc_limit,
    }

    print("=" * 96)
    print("Stage 05 | Full paper benchmarks | Enhanced MemForest vs Baseline MemForest vs Uncompressed")
    print(f"  tag        : {args.tag}   (workdir {workdir})")
    print(f"  benchmarks : {', '.join(bench_names)}")
    print(f"  seed       : {args.seed}")
    print(f"  keep_ratio : {args.keep_ratio}  (compression {100 * (1 - args.keep_ratio):.0f}%)")
    print(f"  phases     : {', '.join(phases)}")
    print(f"  reader     : {reader_model or RT.LLM_MODEL_NAME}")
    if args.reader_only:
        print(
            f"  reader-only: stores reused untouched, QA checkpoints suffixed "
            f"'{reader_suffix or '__concise'}'"
        )
    print("  LoRA adapter reused WITHOUT retraining (zero-leakage generalization)")
    print("=" * 96, flush=True)

    # ------------------------------------------------------------------ #
    # Sample selection + dataset loading
    # ------------------------------------------------------------------ #
    all_samples: List[Sample] = []
    speakers_by_bench: Dict[str, set] = {}
    dataset_stats: Dict[str, Any] = {}
    selections: Dict[str, Any] = {}

    for name in bench_names:
        adapter = ADAPTERS[name]
        data = adapter.loader()
        limit = limits[name]
        if name == "locomo":
            indices = list(range(len(data))) if limit <= 0 else list(range(min(limit, len(data))))
        else:
            indices = stratified_select(
                data, lambda item: adapter.category((adapter.qa_rows(item) or [{}])[0]), limit, args.seed
            )
        samples = [
            build_sample(adapter, data[i], ordinal, args.skim or None)
            for ordinal, i in enumerate(indices)
        ]
        if args.max_qa:
            for sample in samples:
                sample.qa = sample.qa[: args.max_qa]
        all_samples.extend(samples)

        speakers: set = set()
        for sample in samples:
            speakers |= sample.speakers
        speakers_by_bench[name] = speakers

        n_turns = sum(len(s.turns) for s in samples)
        n_qa = sum(len(s.qa) for s in samples)
        has_evidence = any(evidence_ids(q) for s in samples for q in s.qa)
        dataset_stats[name] = {
            "title": adapter.title,
            "available_samples": len(data),
            "selected_samples": len(samples),
            "selected_indices": indices,
            "n_turns": n_turns,
            "n_qa": n_qa,
            "mean_turns": round(n_turns / max(1, len(samples)), 1),
            "has_evidence_labels": has_evidence,
            "multiple_choice": adapter.multiple_choice,
        }
        selections[name] = {
            "selected_indices": indices,
            "sample_ids": [s.sid for s in samples],
        }
        print(
            f"[select] {adapter.title}: {len(samples)}/{len(data)} samples, "
            f"{n_turns} turns, {n_qa} QA rows, {len(speakers)} participant names",
            flush=True,
        )

    manifest = {
        "tag": args.tag,
        "seed": args.seed,
        "keep_ratio": args.keep_ratio,
        "compression": f"{100 * (1 - args.keep_ratio):.0f}%",
        "batch_size": args.batch_size,
        "compressor": args.compressor,
        "compress_token_budget": RT.COMPRESS_TOKEN_BUDGET,
        "top_k": args.top_k,
        "skim": args.skim,
        "max_qa": args.max_qa,
        "phases": phases,
        "benchmarks": bench_names,
        "limits": limits,
        "datasets": dataset_stats,
        "selections": selections,
        "cluster_ratio": CLUSTER_RATIO,
        "semantic_time_alpha": SEMANTIC_TIME_ALPHA,
        "time_window_size": TIME_WINDOW_SIZE,
        "excluded": {
            "M3-Bench": (
                "Requires the separate ByteDance M3-Agent stack (video inputs, "
                "Qwen-Omni/vLLM and flash-attn); out of scope for this 8 GB VRAM "
                "text-only pipeline."
            )
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    if args.reader_only:
        # The manifest describes the store-producing run; a reader-only pass must
        # not rewrite it, or the original configuration would be lost.
        print(f"[save] manifest left untouched (reader-only) -> {manifest_path}", flush=True)
    else:
        _json_dump(manifest_path, manifest)
        print(f"[save] manifest -> {manifest_path}", flush=True)

    # ------------------------------------------------------------------ #
    # Phase: prepare (uncompressed stores + vocab)
    # ------------------------------------------------------------------ #
    def vocab_path(bench: str) -> Path:
        return workdir / f"vocab_{bench}.json"

    def store_path(sample: Sample, kind: str) -> Path:
        return workdir / f"store_{sample.bench}__{sample.sid}__{kind}.pkl"

    def metrics_path(sample: Sample) -> Path:
        return workdir / f"metrics_{sample.bench}__{sample.sid}.json"

    def qa_metrics_path(sample: Sample) -> Path:
        """Where the QA phase writes its scores.

        A reader-only pass must not overwrite the retrieval/QA checkpoints that
        the original run produced, so it writes to a sibling file that the
        report phase prefers when present.
        """
        if args.reader_only:
            return workdir / f"metrics_{sample.bench}__{sample.sid}__concise{reader_suffix}.json"
        return metrics_path(sample)

    # Guard against any adapter whose sample id is not unique: a collision would
    # silently overwrite another sample's checkpoint.
    seen_keys: Dict[str, int] = {}
    for sample in all_samples:
        seen_keys[sample.key] = seen_keys.get(sample.key, 0) + 1
    collisions = {k: v for k, v in seen_keys.items() if v > 1}
    if collisions:
        raise SystemExit(f"non-unique sample keys would collide on disk: {collisions}")

    if "prepare" in phases:
        print("\n" + "-" * 96)
        print("PHASE prepare | uncompressed stores + frozen entity vocabulary")
        print("-" * 96, flush=True)
        embedder = RT.Embedder(device="cuda")
        print(f"[embed] {RT.EMBED_MODEL_NAME} ready (dim={embedder.dim})", flush=True)

        for name in bench_names:
            samples = [s for s in all_samples if s.bench == name]
            vpath = vocab_path(name)
            if vpath.exists() and not args.refresh:
                vocab = set(_json_load(vpath))
                print(f"[vocab] {name}: reused {len(vocab)} frozen tokens")
            else:
                vocab = build_vocab(samples, speakers_by_bench[name])
                _json_dump(vpath, sorted(vocab))
                print(f"[vocab] {name}: {len(vocab)} frozen tokens -> {vpath.name}")

            for sample in samples:
                path = store_path(sample, "uncompressed")
                if path.exists() and not args.refresh:
                    continue
                t0 = time.time()
                nodes = build_nodes(sample.turns, f"{name}_{sample.sid}", embedder)
                _pickle_dump(
                    path,
                    {
                        "nodes": nodes,
                        "meta": {
                            "bench": name,
                            "sid": sample.sid,
                            "ordinal": sample.ordinal,
                            "n_turns": len(sample.turns),
                        },
                    },
                )
                print(
                    f"[prepare] {name}#{sample.sid}: {len(nodes)} nodes "
                    f"({time.time() - t0:.0f}s)",
                    flush=True,
                )
                free_memory()

        embedder.unload()
        free_memory()
        print(f"[prepare] done. VRAM {torch.cuda.memory_allocated() / 1e6:.1f} MB", flush=True)

    # ------------------------------------------------------------------ #
    # Phase: baseline compression (official algorithm, unadapted LLM)
    # ------------------------------------------------------------------ #
    if "baseline" in phases:
        print("\n" + "-" * 96)
        print("PHASE baseline | official clustering + official prompt (unadapted base LLM)")
        print("-" * 96, flush=True)
        pending = [
            s for s in all_samples
            if not (store_path(s, "baseline").exists() and not args.refresh)
        ]
        if pending:
            embedder = RT.Embedder(device="cuda")
            model, tokenizer = RT.load_llm_4bit()
            print(
                f"[model] base {RT.LLM_MODEL_NAME} ({len(pending)} samples to compress), "
                f"VRAM {torch.cuda.memory_allocated() / 1e9:.2f} GB",
                flush=True,
            )
            for sample in pending:
                t0 = time.time()
                vocab = set(_json_load(vocab_path(sample.bench)))
                blob = _pickle_load(store_path(sample, "uncompressed"))
                nodes = blob["nodes"]
                clusters = cluster_sample(nodes, sample.ordinal, dual=False)
                expected_after = sum(
                    target_keep_count(len(c), args.keep_ratio) for c in clusters.values()
                )
                final_nodes, cluster_stats = _prepare.compress_clusters_batched(
                    clusters, args.keep_ratio, args.batch_size, vocab,
                    embedder, model, tokenizer,
                    progress_desc=f"{sample.bench}#{sample.sid}-baseline",
                )
                info = retention_for(final_nodes, nodes, vocab)
                _pickle_dump(
                    store_path(sample, "baseline"),
                    {
                        "nodes": final_nodes,
                        "meta": {
                            "bench": sample.bench,
                            "sid": sample.sid,
                            "kind": "baseline",
                            "nodes_before": len(nodes),
                            "nodes_after": len(final_nodes),
                            "clusters": len(clusters),
                            "expected_after": expected_after,
                            "cluster_stats": cluster_stats,
                            "atom_retention": info["retention"],
                            "seconds": round(time.time() - t0, 1),
                        },
                    },
                )
                print(
                    f"[baseline] {sample.bench}#{sample.sid}: {len(nodes)} -> {len(final_nodes)} "
                    f"nodes ({100 * (1 - len(final_nodes) / max(1, len(nodes))):.1f}% compressed), "
                    f"atoms {100 * info['retention']:.2f}%, {time.time() - t0:.0f}s",
                    flush=True,
                )
                del clusters, final_nodes, blob, nodes
                free_memory()
            RT.unload_llm(model, tokenizer)
            embedder.unload()
            free_memory()
        else:
            print("[baseline] all samples already checkpointed", flush=True)
        print(f"[baseline] done. VRAM {torch.cuda.memory_allocated() / 1e6:.1f} MB", flush=True)

    # ------------------------------------------------------------------ #
    # Phase: enhanced compression (entity-aware MST + DPO LoRA + safeguard)
    # ------------------------------------------------------------------ #
    if "enhanced" in phases:
        print("\n" + "-" * 96)
        print("PHASE enhanced | entity-aware MST + DPO LoRA + bounded lossless safeguard")
        print("-" * 96, flush=True)
        adapter_path = ARTIFACTS / "memforest_dpo_lora"
        if args.compressor == "qwen25_3b_dpo" and not adapter_path.exists():
            raise SystemExit(f"missing LoRA adapter {adapter_path} (run 02_train_dpo.py first)")
        pending = [
            s for s in all_samples
            if not (store_path(s, "enhanced").exists() and not args.refresh)
        ]
        if pending:
            embedder = RT.Embedder(device="cuda")
            if args.compressor == "qwen35_4b_sft_dpo":
                RT.CHAT_TEMPLATE_KWARGS["enable_thinking"] = False
                model, tokenizer = RT.load_llm_4bit(
                    model_name=RT.COMPRESSOR_MODEL_NAME,
                    adapter_path=RT.COMPRESSOR_ADAPTER_REPO,
                    model_class=RT.COMPRESSOR_MODEL_CLASS,
                    revision=RT.COMPRESSOR_REVISION,
                    adapter_subfolder=RT.COMPRESSOR_ADAPTER_SUBFOLDER,
                )
                model_label = (
                    f"{RT.COMPRESSOR_MODEL_NAME} + {RT.COMPRESSOR_ADAPTER_SUBFOLDER} LoRA"
                )
            else:
                model, tokenizer = RT.load_llm_4bit(adapter_path=str(adapter_path))
                model_label = f"{RT.LLM_MODEL_NAME} + LoRA"
            print(
                f"[model] {model_label} ({len(pending)} samples), "
                f"VRAM {torch.cuda.memory_allocated() / 1e9:.2f} GB",
                flush=True,
            )
            for sample in pending:
                t0 = time.time()
                vocab = set(_json_load(vocab_path(sample.bench)))
                blob = _pickle_load(store_path(sample, "uncompressed"))
                nodes = [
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
                    for n in blob["nodes"]
                ]
                nodes = list(RT.initialize_from_uncompressed(nodes, embedder))
                clusters = cluster_sample(nodes, sample.ordinal, dual=True)
                expected_after = sum(
                    target_keep_count(len(c), args.keep_ratio) for c in clusters.values()
                )
                final_nodes, cluster_stats = _enhanced.compress_clusters_enhanced(
                    clusters, args.keep_ratio, args.batch_size, vocab,
                    embedder, model, tokenizer,
                    progress_desc=f"{sample.bench}#{sample.sid}-enhanced",
                )
                info = retention_for(final_nodes, nodes, vocab)
                _pickle_dump(
                    store_path(sample, "enhanced"),
                    {
                        "nodes": final_nodes,
                        "meta": {
                            "bench": sample.bench,
                            "sid": sample.sid,
                            "kind": "enhanced",
                            "nodes_before": len(nodes),
                            "nodes_after": len(final_nodes),
                            "clusters": len(clusters),
                            "expected_after": expected_after,
                            "cluster_stats": cluster_stats,
                            "atom_retention": info["retention"],
                            "adapter": str(adapter_path),
                            "compressor": args.compressor,
                            "seconds": round(time.time() - t0, 1),
                        },
                    },
                )
                print(
                    f"[enhanced] {sample.bench}#{sample.sid}: {len(nodes)} -> {len(final_nodes)} "
                    f"nodes ({100 * (1 - len(final_nodes) / max(1, len(nodes))):.1f}% compressed), "
                    f"atoms {100 * info['retention']:.2f}%, {time.time() - t0:.0f}s",
                    flush=True,
                )
                del clusters, final_nodes, nodes, blob
                free_memory()
            RT.unload_llm(model, tokenizer)
            embedder.unload()
            free_memory()
        else:
            print("[enhanced] all samples already checkpointed", flush=True)
        print(f"[enhanced] done. VRAM {torch.cuda.memory_allocated() / 1e6:.1f} MB", flush=True)

    # ------------------------------------------------------------------ #
    # Phase: retrieval metrics
    # ------------------------------------------------------------------ #
    if "retrieval" in phases:
        print("\n" + "-" * 96)
        print("PHASE retrieval | Recall@1/5/10 + MRR@10 per store")
        print("-" * 96, flush=True)
        embedder = RT.Embedder(device="cuda")
        for sample in all_samples:
            adapter = ADAPTERS[sample.bench]
            only_retrieval = all(
                store_path(sample, kind).exists() for kind in ("uncompressed", "baseline", "enhanced")
            )
            if not only_retrieval:
                print(f"[retrieval] {sample.key}: missing store, skipped", flush=True)
                continue
            had_metrics = metrics_path(sample).exists()
            metrics = _json_load(metrics_path(sample)) if had_metrics else {"bench": sample.bench, "sid": sample.sid}
            needs = args.refresh or not (had_metrics and "retrieval" in metrics)
            if not needs:
                continue

            vocab = set(_json_load(vocab_path(sample.bench)))
            stores = {
                kind: _pickle_load(store_path(sample, kind))["nodes"]
                for kind in ("uncompressed", "baseline", "enhanced")
            }
            store_map = {
                "Uncompressed 100%": stores["uncompressed"],
                "Baseline MemForest 70%": stores["baseline"],
                "Enhanced MemForest 70%": stores["enhanced"],
            }

            questions = sample.qa
            qvecs = embedder.encode([adapter.question(q) for q in questions], is_query=True)
            t0 = time.time()
            for label in STORE_ORDER:
                nodes = store_map[label]
                if not nodes:
                    metrics.setdefault("retrieval", {})[label] = {"n_questions": 0}
                    continue
                gold = gold_index_map(nodes, questions)
                gold_sets = [gold[qi] for qi in range(len(questions))]
                retriever = HybridRetriever(nodes, mode=STORE_MODE[label])
                metrics.setdefault("retrieval", {})[label] = evaluate_retrieval(
                    retriever, questions, qvecs, gold_sets, adapter
                )
                free_memory(retriever)
            _json_dump(metrics_path(sample), metrics)
            summary = {
                label: metrics["retrieval"][label].get("Recall@5", 0.0)
                for label in STORE_ORDER
            }
            print(
                f"[retrieval] {sample.key}: n={len(questions)} "
                + " ".join(f"{label.split()[0]} R@5={v:.3f}" for label, v in summary.items())
                + f" ({time.time() - t0:.0f}s)",
                flush=True,
            )
            del stores, store_map
            free_memory()
        embedder.unload()
        free_memory()
        print(f"[retrieval] done. VRAM {torch.cuda.memory_allocated() / 1e6:.1f} MB", flush=True)

    # ------------------------------------------------------------------ #
    # Phase: end-to-end QA
    # ------------------------------------------------------------------ #
    peak_vram_gb = 0.0
    if "qa" in phases and not args.skip_qa:
        reader_label = reader_model or RT.LLM_MODEL_NAME
        print("\n" + "-" * 96)
        print(f"PHASE qa | {reader_label} reader over top-{args.top_k} retrieved memories")
        if args.concise_reader:
            print(
                "  reader prompts: "
                + (
                    "auto (concise for free-text QA, legacy option-matching for MCQ)"
                    if args.reader_prompt == "auto"
                    else args.reader_prompt
                )
                + f" | query-focused facts (top-{READER_FACTS_QA} QA / top-{READER_FACTS_MCQ} MCQ)"
            )
            if args.include_state_updates:
                print(
                    f"  state_updates: injected (top-{READER_STATE_UPDATES} genuine "
                    "transitions per Enhanced node; recovery meta-logs filtered)"
                )
        print(
            f"  reader budget: batch={args.reader_batch_size}, "
            f"token_budget={args.reader_token_budget}, "
            f"max_prompt_tokens={args.reader_max_prompt_tokens} "
            f"(middle-out truncation keeps the last {RT.PROMPT_TAIL_TOKENS} tokens)"
        )
        print("-" * 96, flush=True)
        todo = []
        for sample in all_samples:
            if not all(store_path(sample, k).exists() for k in ("uncompressed", "baseline", "enhanced")):
                continue
            if qa_metrics_path(sample).exists():
                existing = _json_load(qa_metrics_path(sample))
                if "qa" in existing and not args.refresh:
                    continue
            todo.append(sample)
        if todo:
            # Query vectors are computed first and the embedder is unloaded before
            # the reader loads: the 7B reader's 4-bit weights plus the embedder
            # would otherwise leave too little headroom on an 8 GB card.
            embedder = RT.Embedder(device="cuda")
            query_vectors: Dict[str, np.ndarray] = {}
            for sample in todo:
                adapter = ADAPTERS[sample.bench]
                query_vectors[sample.key] = embedder.encode(
                    [adapter.question(q) for q in sample.qa], is_query=True
                )
            embedder.unload()
            free_memory()
            model, tokenizer = RT.load_llm_4bit(model_name=reader_model or None)
            torch.cuda.reset_peak_memory_stats()
            print(
                f"[model] reader {reader_label} ready ({len(todo)} samples), "
                f"VRAM {torch.cuda.memory_allocated() / 1e9:.2f} GB",
                flush=True,
            )
            for sample in todo:
                adapter = ADAPTERS[sample.bench]
                fact_limit = reader_fact_limit(adapter, args.reader_facts)
                prompt_family = reader_prompt_family(adapter, args.reader_prompt)
                gen = reader_generation_settings(adapter, prompt_family == "concise")
                t0 = time.time()
                stores = {
                    kind: _pickle_load(store_path(sample, kind))["nodes"]
                    for kind in ("uncompressed", "baseline", "enhanced")
                }
                store_map = {
                    "Uncompressed 100%": stores["uncompressed"],
                    "Baseline MemForest 70%": stores["baseline"],
                    "Enhanced MemForest 70%": stores["enhanced"],
                }
                questions = sample.qa
                qvecs = query_vectors[sample.key]

                pending: List[Tuple[str, int, dict]] = []
                prompts: List[str] = []
                for label in STORE_ORDER:
                    nodes = store_map[label]
                    if not nodes:
                        continue
                    retriever = HybridRetriever(nodes, mode=STORE_MODE[label])
                    for qi, (qa, qvec) in enumerate(zip(questions, qvecs)):
                        question = adapter.question(qa)
                        hits = retriever.search(question, qvec, top_k=args.top_k)
                        if args.concise_reader:
                            memories = [
                                reader_memory_text(
                                    h["node"], question, fact_limit,
                                    include_state_updates=args.include_state_updates,
                                )
                                for h in hits
                            ]
                        else:
                            memories = [record_text(h["node"]) for h in hits]
                        pending.append((label, qi, qa))
                        prompts.append(
                            qa_prompt_for(
                                adapter, qa, memories, tokenizer,
                                concise=prompt_family == "concise",
                            )
                        )
                    free_memory(retriever)

                raws = RT.batched_generate(
                    model, tokenizer, prompts, batch_size=args.reader_batch_size,
                    do_sample=gen["do_sample"], max_new_tokens=gen["max_new_tokens"],
                    max_prompt_tokens=args.reader_max_prompt_tokens,
                    token_budget=args.reader_token_budget,
                    progress_desc=f"{sample.key}-qa",
                )

                qa_metrics: Dict[str, Any] = {}
                for label in STORE_ORDER:
                    qa_metrics[label] = {
                        "n_questions": 0,
                        "QA F1": 0.0,
                        "ExactMatch": 0.0,
                        "OptionMatch": 0.0,
                        "by_category": {},
                    }
                cat_acc: Dict[str, Dict[str, Dict[str, float]]] = {
                    label: defaultdict(lambda: {"n": 0, "f1": 0.0, "em": 0.0, "om": 0.0, "omn": 0})
                    for label in STORE_ORDER
                }
                samples_out: List[Dict[str, Any]] = []
                for (label, _qi, qa), raw in zip(pending, raws):
                    scored = score_qa(adapter, qa, raw)
                    bucket = qa_metrics[label]
                    bucket["n_questions"] += 1
                    bucket["QA F1"] += scored["f1"]
                    bucket["ExactMatch"] += scored["em"]
                    if "option_match" in scored:
                        bucket["OptionMatch"] += scored["option_match"]
                    catb = cat_acc[label][adapter.category(qa)]
                    catb["n"] += 1
                    catb["f1"] += scored["f1"]
                    catb["em"] += scored["em"]
                    if "option_match" in scored:
                        catb["omn"] += 1
                        catb["om"] += scored["option_match"]
                    if label == "Enhanced MemForest 70%" and len(samples_out) < 40:
                        samples_out.append(scored)

                for label in STORE_ORDER:
                    bucket = qa_metrics[label]
                    n = max(1, bucket["n_questions"])
                    bucket["QA F1"] /= n
                    bucket["ExactMatch"] /= n
                    bucket["OptionMatch"] /= n
                    bucket["by_category"] = {
                        adapter.category_label(cat): {
                            "n": b["n"],
                            "QA F1": b["f1"] / max(1, b["n"]),
                            "ExactMatch": b["em"] / max(1, b["n"]),
                            "OptionMatch": (b["om"] / b["omn"]) if b["omn"] else None,
                        }
                        for cat, b in sorted(cat_acc[label].items())
                    }
                qa_metrics["_samples"] = samples_out

                qpath = qa_metrics_path(sample)
                metrics = _json_load(qpath) if qpath.exists() else {
                    "bench": sample.bench, "sid": sample.sid
                }
                metrics["qa"] = qa_metrics
                _json_dump(qpath, metrics)
                print(
                    f"[qa] {sample.key}: {len(pending)} answers "
                    + " ".join(
                        f"{label.split()[0]} F1={qa_metrics[label]['QA F1']:.3f}"
                        for label in STORE_ORDER
                    )
                    + f" ({time.time() - t0:.0f}s)",
                    flush=True,
                )
                del stores, store_map
                free_memory()
            peak_gb = torch.cuda.max_memory_reserved() / 1e9
            peak_vram_gb = peak_gb
            RT.unload_llm(model, tokenizer)
            del query_vectors
            free_memory()
            print(
                f"[qa] peak reader VRAM {peak_gb:.2f} GB "
                f"(budget 7.2 GB, batch={args.reader_batch_size}, "
                f"token_budget={args.reader_token_budget})",
                flush=True,
            )
        else:
            print("[qa] all samples already scored", flush=True)
        print(f"[qa] done. VRAM {torch.cuda.memory_allocated() / 1e6:.1f} MB", flush=True)

    # ------------------------------------------------------------------ #
    # Phase: aggregate + report
    # ------------------------------------------------------------------ #
    print("\n" + "-" * 96)
    print("PHASE report | aggregation, Markdown tables, JSON")
    print("-" * 96, flush=True)

    def mean(values: Iterable[float]) -> float:
        values = [v for v in values if v is not None]
        return float(np.mean(values)) if values else 0.0

    report: Dict[str, Any] = {
        "config": manifest,
        "reader": {
            "model": reader_model or RT.LLM_MODEL_NAME,
            "resolved_path": RT.resolve_llm_path(reader_model or None),
            "quantization": "4-bit NF4 (bnb_4bit_compute_dtype=bfloat16, double_quant=True)",
            "prompt_family": args.reader_prompt,
            "reader_batch_size": args.reader_batch_size,
            "token_budget": args.reader_token_budget,
            "max_prompt_tokens": args.reader_max_prompt_tokens,
            "prompt_tail_tokens": RT.PROMPT_TAIL_TOKENS,
            "top_k": args.top_k,
            "reader_facts_qa": READER_FACTS_QA,
            "reader_facts_mcq": READER_FACTS_MCQ,
            "include_state_updates": bool(args.include_state_updates),
            "reader_state_updates": READER_STATE_UPDATES,
            "reader_only": bool(args.reader_only),
            "peak_vram_gb": round(peak_vram_gb, 2),
        },
        "benchmarks": {},
        "overall": {},
    }

    overall_rows: List[List[str]] = []
    all_markdown: List[str] = []

    for name in bench_names:
        adapter = ADAPTERS[name]
        samples = [s for s in all_samples if s.bench == name]
        per_sample: Dict[str, Any] = {}
        for sample in samples:
            # A reader-only pass stores its QA scores in a sibling checkpoint so
            # the original retrieval/QA metrics stay byte-identical.  Retrieval
            # is not recomputed there, so it is carried over from the original
            # checkpoint to keep the report complete.
            qpath = qa_metrics_path(sample)
            path = qpath if qpath.exists() else metrics_path(sample)
            if not path.exists():
                continue
            blob = _json_load(path)
            if qpath.exists() and qpath != metrics_path(sample) and metrics_path(sample).exists():
                original = _json_load(metrics_path(sample))
                blob = {**original, **blob}
            per_sample[sample.sid] = blob

        if not per_sample:
            report["benchmarks"][name] = {"title": adapter.title, "status": "no metrics"}
            continue

        # ---- retention: recompute per store from the checkpoints ---- #
        # Uncompressed stores are loaded once per sample and reused for all three
        # retention computations, then dropped, so peak RAM stays flat.
        vocab = set(_json_load(vocab_path(name)))
        retention: Dict[str, Any] = {}
        rets_by_kind: Dict[str, Dict[str, float]] = {k: {} for k in ("uncompressed", "baseline", "enhanced")}
        before_by_kind: Dict[str, int] = {k: 0 for k in ("uncompressed", "baseline", "enhanced")}
        after_by_kind: Dict[str, int] = {k: 0 for k in ("uncompressed", "baseline", "enhanced")}
        for sample in samples:
            upath = store_path(sample, "uncompressed")
            if not upath.exists():
                continue
            uncompressed = _pickle_load(upath)["nodes"]
            for kind in ("uncompressed", "baseline", "enhanced"):
                path = store_path(sample, kind)
                if not path.exists():
                    continue
                nodes = _pickle_load(path)["nodes"]
                rets_by_kind[kind][sample.sid] = retention_for(nodes, uncompressed, vocab)["retention"]
                before_by_kind[kind] += len(uncompressed)
                after_by_kind[kind] += len(nodes)
                del nodes
            del uncompressed
            free_memory()

        for kind, label in zip(("uncompressed", "baseline", "enhanced"), STORE_ORDER):
            per_sample_ret = rets_by_kind[kind]
            retention[label] = {
                "n_samples": len(per_sample_ret),
                "nodes_before": before_by_kind[kind],
                "nodes_after": after_by_kind[kind],
                "retention": mean(per_sample_ret.values()),
                "per_sample": per_sample_ret,
            }

        # ---- retrieval ---- #
        # PersonaMem ships no evidence labels, so Recall/MRR are undefined there
        # and are reported as "n/a" rather than as a misleading 0.0.
        has_evidence = dataset_stats[name]["has_evidence_labels"]

        def relabel(rows: Sequence[dict], key: str) -> List[dict]:
            """Normalise stored category keys to their display labels.

            Per-sample metrics are written by whichever code version produced
            them, so a checkpoint may hold raw ids ("1") or hyphenated names
            ("temporal-reasoning").  Remapping here keeps the aggregate table
            free of duplicate rows for the same category.
            """
            out = []
            for row in rows:
                if not row:
                    continue
                merged: Dict[str, Any] = {}
                for cat, cell in (row.get(key) or {}).items():
                    label = adapter.category_label(cat)
                    if label in merged:
                        prev = merged[label]
                        n = prev["n"] + cell["n"]
                        for field in cell:
                            if field == "n":
                                continue
                            if prev.get(field) is None or cell.get(field) is None:
                                prev[field] = None
                            else:
                                prev[field] = (prev[field] * prev["n"] + cell[field] * cell["n"]) / max(1, n)
                        prev["n"] = n
                    else:
                        merged[label] = dict(cell)
                out.append({**row, key: merged})
            return out

        retrieval: Dict[str, Any] = {}
        for label in STORE_ORDER:
            rows = [per_sample[sid]["retrieval"][label] for sid in per_sample if "retrieval" in per_sample[sid]]
            rows = relabel([r for r in rows if r and r.get("n_questions")], "by_category")
            retrieval[label] = {
                "n_samples": len(rows),
                "n_questions": int(sum(r["n_questions"] for r in rows)),
                "has_evidence_labels": has_evidence,
                "Recall@1": mean(r.get("Recall@1", 0.0) for r in rows),
                "Recall@5": mean(r.get("Recall@5", 0.0) for r in rows),
                "Recall@10": mean(r.get("Recall@10", 0.0) for r in rows),
                "MRR@10": mean(r.get("MRR@10", 0.0) for r in rows),
                "by_category": {},
            }
            cat_names: set = set()
            for r in rows:
                cat_names |= set(r.get("by_category", {}).keys())
            for cat in cat_names:
                cat_rows = [r["by_category"][cat] for r in rows if cat in r.get("by_category", {})]
                retrieval[label]["by_category"][cat] = {
                    "n": int(sum(c["n"] for c in cat_rows)),
                    "Recall@1": mean(c.get("Recall@1", 0.0) for c in cat_rows),
                    "Recall@5": mean(c.get("Recall@5", 0.0) for c in cat_rows),
                    "Recall@10": mean(c.get("Recall@10", 0.0) for c in cat_rows),
                    "MRR@10": mean(c.get("MRR@10", 0.0) for c in cat_rows),
                }

        # ---- qa ---- #
        qa_summary: Dict[str, Any] = {}
        for label in STORE_ORDER:
            rows = [
                per_sample[sid]["qa"][label]
                for sid in per_sample
                if "qa" in per_sample[sid] and label in per_sample[sid]["qa"]
            ]
            rows = relabel([r for r in rows if r.get("n_questions")], "by_category")
            if not rows:
                continue
            qa_summary[label] = {
                "n_samples": len(rows),
                "n_questions": int(sum(r["n_questions"] for r in rows)),
                "QA F1": mean(r.get("QA F1", 0.0) for r in rows),
                "ExactMatch": mean(r.get("ExactMatch", 0.0) for r in rows),
                "OptionMatch": mean(r.get("OptionMatch", 0.0) for r in rows),
                "by_category": {},
            }
            cat_names = set()
            for r in rows:
                cat_names |= set(r.get("by_category", {}).keys())
            for cat in cat_names:
                cat_rows = [r["by_category"][cat] for r in rows if cat in r.get("by_category", {})]
                qa_summary[label]["by_category"][cat] = {
                    "n": int(sum(c["n"] for c in cat_rows)),
                    "QA F1": mean(c.get("QA F1", 0.0) for c in cat_rows),
                    "ExactMatch": mean(c.get("ExactMatch", 0.0) for c in cat_rows),
                    "OptionMatch": mean(
                        [c.get("OptionMatch") for c in cat_rows if c.get("OptionMatch") is not None]
                    ),
                }

        # ---- Markdown tables ---- #
        ret_table = table_markdown(
            ["Memory store", "Nodes before", "Nodes kept", "Entity/atom retention"],
            [
                [
                    label,
                    f"{retention[label]['nodes_before']:,}",
                    f"{retention[label]['nodes_after']:,}",
                    f"{100 * retention[label]['retention']:.2f}%",
                ]
                for label in STORE_ORDER
            ],
        )
        has_qa = bool(qa_summary)
        headers = ["Memory store"]
        if has_evidence:
            headers += ["Recall@1", "Recall@5", "Recall@10", "MRR@10"]
        else:
            headers += ["Recall@1", "Recall@5", "Recall@10", "MRR@10"]
        if has_qa:
            if adapter.multiple_choice:
                headers += ["OptionMatch", "EM"]
            else:
                headers += ["QA F1", "EM"]
        row_builder = []
        for label in STORE_ORDER:
            r = retrieval[label]
            if has_evidence:
                row = [
                    label,
                    f"{r['Recall@1']:.4f}",
                    f"{r['Recall@5']:.4f}",
                    f"{r['Recall@10']:.4f}",
                    f"{r['MRR@10']:.4f}",
                ]
            else:
                row = [label, "n/a", "n/a", "n/a", "n/a"]
            if has_qa:
                q = qa_summary.get(label, {})
                if adapter.multiple_choice:
                    row += [f"{q.get('OptionMatch', 0.0):.4f}", f"{q.get('ExactMatch', 0.0):.4f}"]
                else:
                    row += [f"{q.get('QA F1', 0.0):.4f}", f"{q.get('ExactMatch', 0.0):.4f}"]
            row_builder.append(row)
        retr_table = table_markdown(headers, row_builder)

        # per-category QA F1 (Enhanced vs Baseline)
        cat_table = ""
        if has_qa:
            # Use display labels consistently: the official order lists raw ids
            # ("1".."4") or underscore names, while the data may use hyphens.
            cats = [adapter.category_label(c) for c in adapter.category_order]
            for label in STORE_ORDER:
                for cat in qa_summary.get(label, {}).get("by_category", {}):
                    if cat not in cats:
                        cats.append(cat)
            cat_rows = []
            for cat in cats:
                row = [cat]
                for label in STORE_ORDER:
                    cell = qa_summary.get(label, {}).get("by_category", {}).get(cat)
                    if not cell:
                        row.append("-")
                    elif adapter.multiple_choice:
                        row.append(f"{cell['OptionMatch']:.4f} (n={cell['n']})")
                    else:
                        row.append(f"{cell['QA F1']:.4f} (n={cell['n']})")
                cat_rows.append(row)
            cat_table = table_markdown(
                ["QA category", "Uncompressed", "Baseline 70%", "Enhanced 70%"], cat_rows
            )

        n_qa_total = int(sum(len(s.qa) for s in samples))
        block = [
            f"#### {adapter.title}",
            "",
            f"- samples: **{len(samples)}** (of {dataset_stats[name]['available_samples']} available)",
            f"- QA rows: **{n_qa_total}**"
            + (" (multiple-choice)" if adapter.multiple_choice else ""),
            f"- turns indexed: **{dataset_stats[name]['n_turns']}**",
            "",
            "**Entity & number retention**",
            "",
            ret_table,
            "",
            "**Retrieval + end-to-end QA**",
            "",
            retr_table,
            "",
        ]
        if cat_table:
            block += ["**Per-category QA F1**", "", cat_table, ""]
        all_markdown.append("\n".join(block))

        report["benchmarks"][name] = {
            "title": adapter.title,
            "n_samples": len(samples),
            "n_qa": n_qa_total,
            "n_turns": dataset_stats[name]["n_turns"],
            "retention": retention,
            "retrieval": retrieval,
            "qa": qa_summary,
            "tables": {
                "retention": ret_table,
                "retrieval": retr_table,
                "qa_by_category": cat_table,
            },
            "per_sample": per_sample,
        }

        for label in STORE_ORDER:
            q = qa_summary.get(label, {})
            if adapter.multiple_choice:
                qa_cell = f"{q.get('OptionMatch', 0.0):.4f}" if has_qa else "-"
            else:
                qa_cell = f"{q.get('QA F1', 0.0):.4f}" if has_qa else "-"
            overall_rows.append(
                [
                    adapter.title,
                    label,
                    f"{100 * retention[label]['retention']:.2f}%",
                    f"{retrieval[label]['Recall@1']:.4f}" if has_evidence else "n/a",
                    f"{retrieval[label]['Recall@5']:.4f}" if has_evidence else "n/a",
                    f"{retrieval[label]['MRR@10']:.4f}" if has_evidence else "n/a",
                    qa_cell,
                    f"{q.get('ExactMatch', 0.0):.4f}" if has_qa else "-",
                ]
            )

    overall_table = table_markdown(
        [
            "Benchmark",
            "Memory store",
            "Retention",
            "Recall@1",
            "Recall@5",
            "MRR@10",
            "QA F1 / OptionMatch",
            "EM",
        ],
        overall_rows,
    )
    report["overall"] = {"table": overall_table}

    # ------------------------------------------------------------------ #
    # Side-by-side comparison against the previous (non-concise) report
    # ------------------------------------------------------------------ #
    comparison_table = ""
    reader_comparison_table = ""
    state_updates_table = ""
    state_updates_category_table = ""
    if args.reader_only:
        comparison_table = build_comparison_table(report, bench_names)
        report["comparison"] = {"table": comparison_table}
        report["comparison_baseline"] = str(ARTIFACTS / f"{args.tag}_benchmarks.json")

        # 3B vs 7B reader.  The 3B concise-reader report is the natural baseline
        # for a 7B concise pass; a 3B legacy report is used when no concise one
        # exists yet.
        if args.compare_against:
            previous_path = ARTIFACTS / args.compare_against
        else:
            concise_path = ARTIFACTS / f"{args.tag}_benchmarks_concise_reader.json"
            previous_path = (
                concise_path if concise_path.exists() else ARTIFACTS / f"{args.tag}_benchmarks.json"
            )
        previous = _load_report(previous_path)
        if previous:
            old_label = "3B Reader"
            new_label = f"{_reader_suffix(reader_model).upper()} Reader" if reader_suffix else "3B Reader"
            reader_comparison_table = build_reader_comparison_table(
                report, previous, bench_names, old_label, new_label
            )
            report["reader_comparison"] = {
                "table": reader_comparison_table,
                "baseline": str(previous_path),
                "old_reader": old_label,
                "new_reader": new_label,
                "reader_model": reader_model or RT.LLM_MODEL_NAME,
            }

        # state_updates ablation: the same 7B reader with and without the
        # injected state transitions.  The plain 7B reader report is the natural
        # baseline; the 3B concise report is used when it does not exist yet.
        if args.include_state_updates:
            su_previous_path = ARTIFACTS / f"{args.tag}_benchmarks_{_reader_suffix(reader_model)}_reader.json"
            if not su_previous_path.exists():
                su_previous_path = ARTIFACTS / f"{args.tag}_benchmarks_concise_reader.json"
            su_previous = _load_report(su_previous_path)
            if su_previous:
                su_old_label = f"{_reader_suffix(reader_model).upper()} Reader (without state_updates)"
                su_new_label = f"{_reader_suffix(reader_model).upper()} Reader (with state_updates)"
                state_updates_table = build_state_updates_comparison_table(
                    report, su_previous, bench_names, su_old_label, su_new_label
                )
                state_updates_category_table = build_state_updates_category_table(
                    report, su_previous, bench_names
                )
                report["state_updates_comparison"] = {
                    "table": state_updates_table,
                    "category_table": state_updates_category_table,
                    "baseline": str(su_previous_path),
                    "old_reader": su_old_label,
                    "new_reader": su_new_label,
                    "reader_model": reader_model or RT.LLM_MODEL_NAME,
                    "include_state_updates": True,
                }

    print("\n" + "=" * 96)
    print("STAGE 05 RESULTS - FULL PAPER BENCHMARKS")
    print("=" * 96)
    for block in all_markdown:
        print("\n" + block)
    print("\n" + "=" * 96)
    print("OVERALL (all benchmarks)")
    print("=" * 96)
    print(overall_table)

    if comparison_table:
        print("\n" + "=" * 96)
        print("SIDE-BY-SIDE | Baseline 70% vs Enhanced 70% (previous reader vs concise reader)")
        print("=" * 96)
        print(comparison_table)

    if reader_comparison_table:
        print("\n" + "=" * 96)
        print(
            f"READER COMPARISON | {report['reader_comparison']['old_reader']} vs "
            f"{report['reader_comparison']['new_reader']} "
            f"({report['reader_comparison']['reader_model']})"
        )
        print("=" * 96)
        print(reader_comparison_table)

    if state_updates_table:
        print("\n" + "=" * 96)
        print(
            f"STATE_UPDATES ABLATION | {report['state_updates_comparison']['old_reader']} vs "
            f"{report['state_updates_comparison']['new_reader']} "
            f"({report['state_updates_comparison']['reader_model']})"
        )
        print("=" * 96)
        print(state_updates_table)
        if state_updates_category_table:
            print("\n" + state_updates_category_table)

    report["markdown"] = "\n".join(all_markdown) + "\n\n" + overall_table + "\n"
    if comparison_table:
        report["markdown"] += "\n" + comparison_table + "\n"
    if reader_comparison_table:
        report["markdown"] += "\n" + reader_comparison_table + "\n"
    if state_updates_table:
        report["markdown"] += "\n" + state_updates_table + "\n"
    if state_updates_category_table:
        report["markdown"] += "\n" + state_updates_category_table + "\n"
    _json_dump(out_path, report)
    print(f"\n[save] {out_path}")

    if not args.reader_only:
        readme_section = workdir / "README_section7.md"
        with open(readme_section, "w", encoding="utf-8") as fh:
            fh.write("## 7. Full Paper Benchmarks\n\n")
            fh.write(
                "Every official MemForest benchmark, three-way comparison "
                "(`Uncompressed 100%` / `Baseline MemForest 70%` / `Enhanced MemForest 70%`).\n\n"
            )
            fh.write(
                f"- LoRA adapter `artifacts/memforest_dpo_lora/` was trained on LoCoMo "
                f"conversations 0-2 and is reused **without retraining** everywhere, so "
                f"LoCoMo 3-9, LongMemEval and PersonaMem are held out.\n"
                f"- Sampling is deterministic (`seed={args.seed}`, proportional stratification).\n"
                f"- **M3-Bench is excluded**: it requires the separate ByteDance M3-Agent stack "
                f"(video inputs, Qwen-Omni/vLLM, `flash-attn`), which is out of scope for this "
                f"8 GB VRAM text-only pipeline.\n\n"
            )
            fh.write("\n".join(all_markdown))
            fh.write("\n### Overall\n\n")
            fh.write(overall_table + "\n")
        print(f"[save] README section -> {readme_section}")
    else:
        print("[save] README_section7.md left untouched (reader-only)")
    print(f"[done] VRAM {torch.cuda.memory_allocated() / 1e6:.1f} MB")


if __name__ == "__main__":
    sys.exit(main())
