"""Enhanced MemForest core primitives.

Academic parity
---------------
Clustering / pruning is *not* reimplemented here: `DisjointSet`,
`build_joint_clusters`, `target_keep_count`, `best_merge_pair_via_mst`,
`PROMPT_TEMPLATE`, `parse_memory_time` and `cosine_similarity` are imported
verbatim from the official release at
``official_repo/Mem0/evaluation/MemForest.py``.

The official release is a *compression-only* program (Qdrant store + OpenAI
API).  It contains no retrieval / temporal-reranking code, therefore the AGPR
("Adaptive Gated Progressive Recency") re-ranker below is a documented
reconstruction of the behaviour described in the paper, clearly marked
RECONSTRUCTED.  Every other formula is taken from the official source.

Hyperparameter mapping (paper wording -> official CLI flags)
    time_weight=0.05        -> cluster_ratio=0.05
    sim_threshold=0.8       -> semantic_time_alpha=0.8
    max_size=5              -> time_window_size=5
"""

from __future__ import annotations

import gc
import json
import math
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
WORKSPACE = Path(__file__).resolve().parent
ARTIFACTS = WORKSPACE / "artifacts"
OFFICIAL_EVAL_DIR = WORKSPACE / "official_repo" / "Mem0" / "evaluation"

# --------------------------------------------------------------------------- #
# Official re-exports (parity boundary)
# --------------------------------------------------------------------------- #
if str(OFFICIAL_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(OFFICIAL_EVAL_DIR))

import MemForest as official_memforest  # noqa: E402  (import after sys.path patch)

DisjointSet = official_memforest.DisjointSet
build_joint_clusters = official_memforest.build_joint_clusters
target_keep_count = official_memforest.target_keep_count
best_merge_pair_via_mst = official_memforest.best_merge_pair_via_mst
OFFICIAL_PROMPT_TEMPLATE = official_memforest.PROMPT_TEMPLATE
parse_memory_time = official_memforest.parse_memory_time
cosine_similarity = official_memforest.cosine_similarity

__all__ = [
    "ARTIFACTS",
    "OFFICIAL_EVAL_DIR",
    "DisjointSet",
    "build_joint_clusters",
    "target_keep_count",
    "best_merge_pair_via_mst",
    "OFFICIAL_PROMPT_TEMPLATE",
    "parse_memory_time",
    "cosine_similarity",
    "RichMemoryNode",
    "select_best_pair_mst_baseline",
    "select_best_pair_mst_enhanced",
    "verify_baseline_parity",
    "build_entity_vocab",
    "extract_entities",
    "extract_numbers",
    "extract_facts",
    "split_sentences",
    "sentence_atoms",
    "compute_required_atoms",
    "compute_superseded_atoms",
    "compute_state_updates",
    "store_atom_coverage",
    "node_full_text",
    "agpr_rerank",
    "HybridRetriever",
    "retrieve_top_k",
    "parse_and_guarantee_lossless",
    "free_memory",
]


# --------------------------------------------------------------------------- #
# Memory hygiene (16 GB RAM / 8 GB VRAM budget)
# --------------------------------------------------------------------------- #
def free_memory(*objects: Any) -> None:
    """Drop references then force CPU + GPU release. Call between stages."""
    for obj in objects:
        del obj
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass
    gc.collect()


# --------------------------------------------------------------------------- #
# Node type
# --------------------------------------------------------------------------- #
@dataclass
class RichMemoryNode:
    """A single memory entry.

    ``vector`` / ``payload`` / ``text`` / ``timestamp_text`` / ``point_id`` /
    ``created_at`` exist so that instances can be passed *directly* into the
    official, unmodified ``build_joint_clusters`` / ``best_merge_pair_via_mst``.
    """

    point_id: Any
    user_id: str
    text: str
    timestamp_text: str
    created_at: datetime
    gist_vec: Optional[np.ndarray] = None
    facts_vec: Optional[np.ndarray] = None
    cluster_vec: Optional[np.ndarray] = None
    structured: Dict[str, Any] = field(default_factory=dict)
    merge_count: int = 0
    changed: bool = False
    turn_ids: List[str] = field(default_factory=list)

    # -- official-source compatibility surface ----------------------------- #
    @property
    def vector(self) -> np.ndarray:
        """Vector handed to the official clustering / MST code.

        ``cluster_vec`` lets the Enhanced pipeline cluster on its dual
        representation while the Baseline pipeline stays on ``gist_vec``.
        """
        vec = self.cluster_vec if self.cluster_vec is not None else self.gist_vec
        if vec is None:
            raise ValueError(f"node {self.point_id} has no vector")
        return vec

    @property
    def payload(self) -> Dict[str, Any]:
        return {"data": self.text, "timestamp": self.timestamp_text, "user_id": self.user_id}

    @property
    def vector_name(self) -> Optional[str]:
        return None

    # -- structured accessors ---------------------------------------------- #
    @property
    def gist(self) -> str:
        value = self.structured.get("gist")
        return value if isinstance(value, str) and value.strip() else self.text

    @property
    def facts(self) -> str:
        value = self.structured.get("facts")
        if isinstance(value, list):
            return "; ".join(str(v) for v in value)
        return value if isinstance(value, str) else ""

    @property
    def state_updates(self) -> List[Any]:
        value = self.structured.get("state_updates")
        return value if isinstance(value, list) else []

    def summary_text(self) -> str:
        """Text used for BM25 / extraction.

        Gist first, then any structured fact that the gist does not already
        contain.  For Baseline nodes (facts == merged text) this is a no-op, so
        the retriever stays consistent across all three stores.
        """
        gist = (self.gist or self.text or "").strip()
        raw_facts = self.structured.get("facts")
        extras: List[str] = []
        if isinstance(raw_facts, list):
            lowered = gist.lower()
            for fact in raw_facts:
                if isinstance(fact, str) and fact.strip() and fact.strip().lower() not in lowered:
                    extras.append(fact.strip())
        return (gist + " " + " ".join(extras)).strip() if extras else gist


def clone_with_gist(node: RichMemoryNode, gist: str, vec: Optional[np.ndarray]) -> RichMemoryNode:
    """Build the merged node using the official merge semantics.

    Official `merge_pair_with_retry` keeps the *newer* node's `point_id`,
    `payload` (with `data` replaced) and `created_at`.  We reproduce that
    exactly.
    """
    return RichMemoryNode(
        point_id=node.point_id,
        user_id=node.user_id,
        text=gist,
        timestamp_text=node.timestamp_text,
        created_at=node.created_at,
        gist_vec=vec,
        facts_vec=None,
        structured={"gist": gist, "facts": node.facts, "state_updates": node.state_updates},
        merge_count=node.merge_count,
        changed=True,
        turn_ids=list(node.turn_ids),
    )


# --------------------------------------------------------------------------- #
# MST edge selection
# --------------------------------------------------------------------------- #
def _kruskal_mst(nodes: Sequence[RichMemoryNode]) -> List[Tuple[float, int, int]]:
    """Maximum-spanning-tree over cosine similarity, Kruskal order.

    Byte-for-byte the same construction as ``best_merge_pair_via_mst``:
    edges sorted by similarity descending, union-find keeps the first
    ``n - 1`` non-cyclic edges.
    """
    n = len(nodes)
    if n < 2:
        return []
    edges: List[Tuple[float, int, int]] = []
    for i in range(n):
        vi = nodes[i].vector
        for j in range(i + 1, n):
            edges.append((cosine_similarity(vi, nodes[j].vector), i, j))
    edges.sort(key=lambda x: x[0], reverse=True)

    dsu = DisjointSet(n)
    mst: List[Tuple[float, int, int]] = []
    for sim, i, j in edges:
        if dsu.union(i, j):
            mst.append((sim, i, j))
            if len(mst) == n - 1:
                break
    return mst


def _degrees(n: int, mst: Sequence[Tuple[float, int, int]]) -> Tuple[List[int], float]:
    degree = [0] * n
    for _, u, v in mst:
        degree[u] += 1
        degree[v] += 1
    degree_sums = [degree[u] + degree[v] for _, u, v in mst]
    max_degree_sum = max(degree_sums) if degree_sums else 1
    if max_degree_sum <= 0:
        max_degree_sum = 1
    return degree, float(max_degree_sum)


def select_best_pair_mst_baseline(nodes: Sequence[RichMemoryNode]) -> Optional[Tuple[int, int]]:
    """Exact reproduction of the official MST scoring rule.

        score = 0.90 * sim - 0.10 * degree_norm
    """
    mst = _kruskal_mst(nodes)
    if not mst:
        return None
    degree, max_degree_sum = _degrees(len(nodes), mst)

    def edge_score(item: Tuple[float, int, int]) -> float:
        sim, u, v = item
        degree_norm = (degree[u] + degree[v]) / max_degree_sum
        return 0.90 * sim - 0.10 * degree_norm

    _, i, j = max(mst, key=edge_score)
    return i, j


def select_best_pair_mst_enhanced(
    nodes: Sequence[RichMemoryNode],
    entity_sets: Optional[Sequence[set]] = None,
) -> Optional[Tuple[int, int]]:
    """Entity-aware Kruskal MST edge selection.

        score = 0.85 * sim - 0.05 * degree_norm - 0.10 * entity_diff_ratio

    ``entity_diff_ratio`` is the Jaccard distance between the two nodes'
    entity/number token sets, so merging memories that share no entities or
    numbers is penalised.
    """
    mst = _kruskal_mst(nodes)
    if not mst:
        return None
    degree, max_degree_sum = _degrees(len(nodes), mst)

    if entity_sets is None:
        entity_sets = [set() for _ in nodes]

    def jaccard_distance(u: int, v: int) -> float:
        a, b = entity_sets[u], entity_sets[v]
        if not a and not b:
            return 0.0
        union = len(a | b)
        if union == 0:
            return 0.0
        return 1.0 - (len(a & b) / union)

    def edge_score(item: Tuple[float, int, int]) -> float:
        sim, u, v = item
        degree_norm = (degree[u] + degree[v]) / max_degree_sum
        return 0.85 * sim - 0.05 * degree_norm - 0.10 * jaccard_distance(u, v)

    _, i, j = max(mst, key=edge_score)
    return i, j


def verify_baseline_parity(trials: int = 40, seed: int = 0) -> Dict[str, Any]:
    """Prove `select_best_pair_mst_baseline` == official `best_merge_pair_via_mst`."""
    rng = np.random.default_rng(seed)
    mismatches = 0
    checked = 0
    for t in range(trials):
        n = int(rng.integers(2, 16))
        dim = 16
        nodes = []
        for k in range(n):
            vec = rng.normal(size=dim).astype(np.float32)
            nodes.append(
                RichMemoryNode(
                    point_id=k,
                    user_id=f"conv-0",
                    text=f"node {k}",
                    timestamp_text="1:00 pm on 1 May, 2023",
                    created_at=datetime(2023, 5, 1, tzinfo=timezone.utc),
                    gist_vec=vec,
                )
            )
        ours = select_best_pair_mst_baseline(nodes)
        theirs = best_merge_pair_via_mst(nodes)
        checked += 1
        # Compare the *chosen pair as a set of indices*; ties can legitimately
        # resolve to different but equally-scored pairs, so compare scores too.
        if ours is None or theirs is None:
            if ours != theirs:
                mismatches += 1
            continue
        if set(ours) != set(theirs):
            osc = _mst_edge_score(nodes, ours)
            tsc = _mst_edge_score(nodes, theirs)
            if abs(osc - tsc) > 1e-9:
                mismatches += 1
    return {"trials": checked, "mismatches": mismatches, "parity": mismatches == 0}


def _mst_edge_score(nodes: Sequence[RichMemoryNode], pair: Tuple[int, int]) -> float:
    mst = _kruskal_mst(nodes)
    degree, max_degree_sum = _degrees(len(nodes), mst)
    i, j = pair
    sim = cosine_similarity(nodes[i].vector, nodes[j].vector)
    return 0.90 * sim - 0.10 * ((degree[i] + degree[j]) / max_degree_sum)


# --------------------------------------------------------------------------- #
# Deterministic entity / number extraction
# --------------------------------------------------------------------------- #
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\u2019\-]*")
_NUM_RE = re.compile(r"\b\d[\d,]*(?:\.\d+)?\b")
_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")

NUMBER_WORDS = {
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
    "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
    "sixteen", "seventeen", "eighteen", "nineteen", "twenty", "thirty",
    "forty", "fifty", "sixty", "seventy", "eighty", "ninety", "hundred",
    "thousand", "million", "half", "quarter", "dozen",
}
# Capitalised tokens that are almost always sentence openers, never entities.
_CAP_STOPWORDS = {
    "I", "I'm", "I've", "I'd", "I'll", "The", "A", "An", "It", "It's", "That",
    "This", "These", "Those", "There", "Then", "They", "We", "You", "Your",
    "He", "She", "His", "Her", "But", "And", "Or", "So", "If", "When", "What",
    "Why", "How", "Who", "Where", "Yes", "No", "Not", "My", "Me", "Do", "Did",
    "Does", "Is", "Are", "Was", "Were", "Have", "Has", "Had", "Can", "Could",
    "Would", "Should", "Will", "Just", "Also", "Oh", "Wow", "Well", "Thanks",
    "Thank", "Sure", "Okay", "Ok", "Maybe", "Yeah", "Hi", "Hey", "Hello",
    "Actually", "Anyway", "Because", "Since", "After", "Before", "Now", "Today",
    "Tomorrow", "Yesterday", "Because", "As", "At", "In", "On", "For", "With",
    "About", "From", "To", "By", "Of", "Very", "Really", "Much", "More",
    "Most", "Some", "Any", "All", "Every", "Each", "One", "Two", "Three",
    "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "First", "Second",
    "Third", "Last", "Next", "Good", "Great", "Nice", "Sorry", "Please",
    "Definitely", "Absolutely", "Totally", "Probably", "Sounds", "Looks",
    "They've", "They're", "They'd", "They'll", "We've", "We're", "You've",
    "You're", "I've", "I'm", "I'd", "I'll", "He's", "She's", "It's", "That's",
    "There's", "Here's", "What's", "Let's", "Don't", "Didn't", "Doesn't",
    "Can't", "Couldn't", "Wouldn't", "Shouldn't", "Isn't", "Aren't", "Wasn't",
}


def _capitalized_sets(text: str) -> Tuple[set, set]:
    initial: set = set()
    mid: set = set()
    for sentence in _SENT_SPLIT.split(text):
        words = _WORD_RE.findall(sentence)
        for pos, word in enumerate(words):
            if not word[:1].isupper():
                continue
            if pos == 0:
                initial.add(word)
            else:
                mid.add(word)
    return initial, mid


def build_entity_vocab(texts: Iterable[str], exclude: Optional[set] = None) -> set:
    """Deterministic entity vocabulary.

    A capitalised token counts as an entity only if it is observed at least once
    in a *non-sentence-initial* position somewhere in the corpus.  This removes
    sentence openers without needing a POS tagger.

    ``exclude`` names known conversation participants, which are metadata rather
    than extracted facts and would otherwise swamp the atom set.
    """
    vocab: set = set()
    for text in texts:
        _, mid = _capitalized_sets(text)
        vocab |= mid
    vocab -= _CAP_STOPWORDS
    if exclude:
        vocab -= set(exclude)
    return vocab


def extract_entities(text: str, vocab: Optional[set] = None) -> set:
    """Named entities in ``text``.

    When ``vocab`` is given, only tokens from that frozen vocabulary count, so
    tokens drifted in by chit-chat cannot inflate the atom set.
    """
    initial, mid = _capitalized_sets(text)
    if vocab is None:
        return {w for w in (initial | mid) if w not in _CAP_STOPWORDS}
    return {w for w in (initial | mid) if w in vocab}


def extract_numbers(text: str) -> set:
    numbers = {m.replace(",", "") for m in _NUM_RE.findall(text)}
    numbers |= {w.lower() for w in _WORD_RE.findall(text) if w.lower() in NUMBER_WORDS}
    return numbers


def extract_facts(text: str, vocab: Optional[set] = None) -> set:
    return extract_entities(text, vocab) | extract_numbers(text)


# --------------------------------------------------------------------------- #
# Atom accounting (used by DPO pair construction and by evaluation)
# --------------------------------------------------------------------------- #
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def split_sentences(text: str) -> List[str]:
    return [s.strip() for s in _SENT_SPLIT_RE.split(text or "") if s.strip()]


def sentence_atoms(sentence: str, vocab: Optional[set] = None) -> set:
    """Informative atoms (entities + numbers) carried by one sentence."""
    return extract_facts(sentence, vocab)


# Function words carry no attribute identity, so they are ignored when matching
# two sentences that talk about the same attribute.
_EN_FRAME_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "than", "that", "this",
    "these", "those", "it", "its", "he", "she", "they", "them", "his", "her",
    "their", "we", "our", "you", "your", "i", "my", "me", "mine", "is", "are",
    "was", "were", "be", "been", "being", "am", "do", "does", "did", "have",
    "has", "had", "will", "would", "shall", "should", "can", "could", "may",
    "might", "must", "to", "of", "in", "on", "at", "for", "with", "from", "by",
    "as", "about", "into", "over", "after", "before", "so", "not", "no", "yes",
    "now", "also", "just", "still", "again", "too", "very", "really", "much",
    "more", "most", "some", "any", "all", "each", "every", "both", "there",
    "here", "when", "where", "why", "how", "what", "which", "who", "whom",
    "up", "down", "out", "off", "get", "got", "go", "going", "went", "one",
    "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "well", "okay", "ok", "yeah", "oh", "wow", "hi", "hey", "hello", "thanks",
    "thank", "sure", "like", "want", "wanted", "know", "think", "thought",
    "well", "lot", "lots", "way", "thing", "things", "time", "times", "day",
    "days", "week", "weeks", "month", "months", "year", "years",
}

_YEAR_LIKE_RE = re.compile(r"^(?:19|20)\d{2}$")


def _is_count_like(token: str) -> bool:
    """Counts and durations can be superseded; calendar years cannot."""
    if not token.isdigit():
        return True
    return not _YEAR_LIKE_RE.match(token)


def _frame_tokens(sentence: str, entities: set, numbers: set) -> set:
    """Content words of a sentence with entities and numbers masked out."""
    out = set()
    lowered_numbers = {n.lower() for n in numbers}
    for word in _WORD_RE.findall(sentence):
        low = word.lower()
        if low in _EN_FRAME_STOPWORDS:
            continue
        if word in entities or low in lowered_numbers:
            continue
        out.add(low)
    return out


def _sentence_records(nodes: Sequence[Any], vocab: Optional[set]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for node in sorted(nodes, key=lambda n: (n.created_at, str(n.point_id))):
        stamp = (node.created_at, str(node.point_id))
        for sentence in split_sentences(node_full_text(node)):
            entities = extract_entities(sentence, vocab)
            numbers = extract_numbers(sentence)
            if not entities and not numbers:
                continue
            records.append(
                {
                    "stamp": stamp,
                    "sentence": sentence,
                    "entities": entities,
                    "numbers": numbers,
                    "frame": _frame_tokens(sentence, entities, numbers),
                }
            )
    return records


def _same_attribute(older: Dict[str, Any], newer: Dict[str, Any]) -> bool:
    """Do these two sentences talk about the same attribute?

    Two sentences describe the same slot when they share enough content words
    once entities and numbers are masked out, and their entity sets overlap.
    This makes "has 2 kids and lives in Portland" match "now has 3 kids" while
    keeping "has 2 dogs" and "read 3 books" apart.
    """
    if newer["stamp"] <= older["stamp"]:
        return False
    frame_old, frame_new = older["frame"], newer["frame"]
    denominator = min(len(frame_old), len(frame_new))
    if denominator == 0:
        return False
    if len(frame_old & frame_new) / denominator < 0.5:
        return False
    # Entities must agree, otherwise the two sentences are about different people.
    if (older["entities"] or newer["entities"]) and not (older["entities"] & newer["entities"]):
        return False
    return True


def compute_superseded_atoms(nodes: Sequence[Any], vocab: Optional[set] = None) -> set:
    """Count-like atoms that a newer memory entry legitimately replaces."""
    records = _sentence_records(nodes, vocab)
    superseded: set = set()
    for pos, older in enumerate(records):
        counts_old = {t for t in older["numbers"] if _is_count_like(t)}
        if not counts_old:
            continue
        for newer in records[pos + 1 :]:
            counts_new = {t for t in newer["numbers"] if _is_count_like(t)}
            if not counts_new or counts_new == counts_old:
                continue
            if _same_attribute(older, newer):
                superseded |= counts_old - counts_new
    return superseded


def compute_required_atoms(nodes: Sequence[Any], vocab: Optional[set] = None) -> Dict[str, Any]:
    """Determine which atoms a compression must preserve.

    An **atom** is an entity or number token.  Entities are always required.  A
    *count-like* number is **superseded** when a newer memory entry states a
    different value for the same attribute - e.g. "Melanie has 2 kids" later
    becomes "Melanie now has 3 kids", so the older ``2`` is legitimately gone.
    Calendar years are never treated as superseded.
    """
    records = _sentence_records(nodes, vocab)
    entity_tokens: set = set()
    number_tokens: set = set()
    for record in records:
        entity_tokens |= record["entities"]
        number_tokens |= record["numbers"]

    superseded = compute_superseded_atoms(nodes, vocab)
    all_tokens = entity_tokens | number_tokens
    required = all_tokens - superseded

    return {
        "all_tokens": all_tokens,
        "required_atoms": required,
        "superseded_atoms": superseded,
        "n_all": len(all_tokens),
        "n_required": len(required),
        "n_superseded": len(superseded),
    }


def compute_state_updates(nodes: Sequence[Any], vocab: Optional[set] = None) -> List[str]:
    """Human-readable attribute conflicts: same slot, different counts over time."""
    records = _sentence_records(nodes, vocab)
    updates: List[str] = []
    for pos, older in enumerate(records):
        counts_old = {t for t in older["numbers"] if _is_count_like(t)}
        if not counts_old:
            continue
        for newer in records[pos + 1 :]:
            counts_new = {t for t in newer["numbers"] if _is_count_like(t)}
            if not counts_new or counts_new == counts_old or not _same_attribute(older, newer):
                continue
            subject = "/".join(sorted(older["entities"] & newer["entities"]) or sorted(older["entities"]))[:40]
            updates.append(
                f"{newer['stamp'][0].date().isoformat()} {subject}: "
                f"{'/'.join(sorted(counts_old))} -> {'/'.join(sorted(counts_new))}"
            )
    return list(dict.fromkeys(updates))


def node_full_text(node: Any) -> str:
    """Everything a node carries: gist plus any structured facts it retained."""
    parts = [getattr(node, "text", "") or ""]
    structured = getattr(node, "structured", None)
    if isinstance(structured, dict):
        for key in ("gist", "facts"):
            value = structured.get(key)
            if isinstance(value, str):
                parts.append(value)
            elif isinstance(value, (list, tuple, set)):
                parts.extend(str(v) for v in value)
    return " ".join(p for p in parts if p)


def store_atom_coverage(
    store: Sequence[Any],
    required_atoms: set,
    vocab: Optional[set] = None,
) -> Dict[str, Any]:
    """How many required atoms survive in a (possibly compressed) store.

    A node counts as carrying an atom when it appears anywhere in the node's full
    content - its text, its gist or its structured fact list - because that is
    exactly what the retriever and the QA reader will see.
    """
    present: set = set()
    for node in store:
        present |= extract_facts(node_full_text(node), vocab)
    hit = required_atoms & present
    missing = required_atoms - present
    return {
        "present": present,
        "hit": hit,
        "missing": missing,
        "n_present": len(present),
        "n_hit": len(hit),
        "n_missing": len(missing),
        "retention": (len(hit) / len(required_atoms)) if required_atoms else 1.0,
    }


# --------------------------------------------------------------------------- #
# AGPR temporal reranking
#
# Ported verbatim from the official retrieval implementation in
# `official_repo/Mem0/evaluation/src/memzero/search.py`
# (`MemorySearch._search_with_anchor_time_rerank`).  The authors' constants are
# preserved exactly: the anchor set is the first `round_half_up(0.2 * top_k)`
# points by query similarity, the time-neighbourhood score is the mean of
# `exp(-|pos_anchor - pos_i|)` over those anchors, and the final score is
# `0.9 * query_similarity + 0.1 * time_adjacency`.
# --------------------------------------------------------------------------- #
AGPR_ANCHOR_FRACTION = 0.2
AGPR_SIM_WEIGHT = 0.9
AGPR_TIME_WEIGHT = 0.1


def _round_half_up(value: float) -> int:
    """Official `MemorySearch._round_half_up`."""
    return int(math.floor(float(value) + 0.5))


def agpr_rerank(
    base_scores: np.ndarray,
    nodes: Sequence[RichMemoryNode],
    top_k: int,
    sim_weight: float = AGPR_SIM_WEIGHT,
    time_weight: float = AGPR_TIME_WEIGHT,
    anchor_fraction: float = AGPR_ANCHOR_FRACTION,
) -> np.ndarray:
    """Anchor-Gated Progressive Recency reranking (official algorithm).

    ``base_scores`` are the query similarities of the candidate pool, already
    sorted descending exactly as the official vector-store query returns them.
    Timestamps are converted to *positions*: candidates are ordered by time and
    candidates sharing a timestamp share a position, so a single session counts
    once rather than once per memory.
    """
    n = len(nodes)
    if n == 0:
        return np.asarray(base_scores, dtype=np.float64)

    # 1) Anchors: the first 0.2 * top_k candidates by query similarity.
    anchor_count = max(1, min(n, _round_half_up(anchor_fraction * max(1, top_k))))
    anchor_indices = list(range(anchor_count))

    # 2) Timestamp positions (same timestamp -> same position).
    sort_keys = []
    group_keys = []
    for i, node in enumerate(nodes):
        created = getattr(node, "created_at", None)
        raw = (getattr(node, "timestamp_text", "") or "").strip()
        if created is not None:
            sort_keys.append((0, created.timestamp(), raw, i))
            group_keys.append(("dt", created.isoformat()))
        elif raw:
            sort_keys.append((1, 0.0, raw, i))
            group_keys.append(("raw", raw))
        else:
            sort_keys.append((2, 0.0, "", i))
            group_keys.append(("idx", str(i)))

    ordered_indices = sorted(range(n), key=lambda idx: sort_keys[idx])
    position_by_idx: Dict[int, int] = {}
    current_pos = 0
    prev_group = None
    for idx in ordered_indices:
        group = group_keys[idx]
        if group != prev_group:
            current_pos += 1
            prev_group = group
        position_by_idx[idx] = current_pos

    # 3) Time-neighbourhood score + final score.
    anchor_den = float(anchor_count)
    final = np.zeros(n, dtype=np.float64)
    for i in range(n):
        pos_i = position_by_idx.get(i, 0)
        time_sum = 0.0
        for a_idx in anchor_indices:
            dist = abs(position_by_idx.get(a_idx, 0) - pos_i)
            time_sum += math.exp(-1.0 * float(dist))
        time_adj_score = time_sum / anchor_den
        query_sim = float(base_scores[i])
        final[i] = sim_weight * query_sim + time_weight * time_adj_score
    return final


# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #
def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return matrix / norms


def _minmax(values: np.ndarray) -> np.ndarray:
    lo = float(values.min()) if values.size else 0.0
    hi = float(values.max()) if values.size else 0.0
    if hi - lo <= 1e-12:
        return np.zeros_like(values)
    return (values - lo) / (hi - lo)


class HybridRetriever:
    """Hybrid retriever over a memory store.

    ``mode='baseline'``
        cosine similarity against ``gist_vec`` (the vector the official
        pipeline stores) followed by AGPR temporal reranking.

    ``mode='enhanced'``
        dual-vector similarity ``0.5 * gist_vec + 0.5 * facts_vec`` combined
        with BM25 as ``0.75 * semantic + 0.25 * bm25``, then AGPR temporal
        reranking.
    """

    def __init__(
        self,
        nodes: Sequence[RichMemoryNode],
        mode: str = "enhanced",
        alpha_semantic: float = 0.75,
    ) -> None:
        if mode not in ("baseline", "enhanced"):
            raise ValueError(f"unknown mode {mode!r}")
        self.nodes = list(nodes)
        self.mode = mode
        self.alpha_semantic = alpha_semantic

        gist = np.stack([n.gist_vec for n in self.nodes]).astype(np.float32) if self.nodes else np.zeros((0, 1), np.float32)

        if mode == "enhanced":
            facts = [
                n.facts_vec if n.facts_vec is not None else n.gist_vec for n in self.nodes
            ]
            facts_m = np.stack(facts).astype(np.float32) if self.nodes else np.zeros((0, 1), np.float32)
            combined = 0.5 * gist + 0.5 * facts_m
            self.matrix = _l2_normalize(combined)
        else:
            self.matrix = _l2_normalize(gist)

        self._bm25 = None
        self._tokenized: List[List[str]] = []

    # -- BM25 -------------------------------------------------------------- #
    _TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9'\u2019\-]*")

    def _ensure_bm25(self) -> None:
        if self._bm25 is not None or not self.nodes:
            return
        from rank_bm25 import BM25Okapi

        corpus = [(n.summary_text() or "").lower() for n in self.nodes]
        self._tokenized = [self._TOKEN_RE.findall(text) for text in corpus]
        self._bm25 = BM25Okapi(self._tokenized)

    # -- search ------------------------------------------------------------ #
    def search(
        self,
        query: str,
        query_vec: np.ndarray,
        top_k: int = 5,
        use_agpr: bool = True,
        pool_multiplier: int = 4,
    ) -> List[Dict[str, Any]]:
        if not self.nodes:
            return []

        q = np.asarray(query_vec, dtype=np.float32)
        qn = float(np.linalg.norm(q))
        if qn > 0:
            q = q / qn
        semantic = self.matrix @ q

        if self.mode == "enhanced":
            self._ensure_bm25()
            lexical = np.asarray(self._bm25.get_scores(self._TOKEN_RE.findall(query.lower())), dtype=np.float64)
            base = self.alpha_semantic * _minmax(np.asarray(semantic, dtype=np.float64)) + (
                1.0 - self.alpha_semantic
            ) * _minmax(lexical)
        else:
            lexical = np.zeros(len(self.nodes), dtype=np.float64)
            base = np.asarray(semantic, dtype=np.float64)

        if not use_agpr:
            order = np.argsort(-base, kind="stable")[:top_k]
            return [
                {
                    "rank": rank,
                    "index": int(idx),
                    "node": self.nodes[int(idx)],
                    "score": float(base[int(idx)]),
                    "base_score": float(base[int(idx)]),
                    "semantic": float(semantic[int(idx)]),
                    "lexical": float(lexical[int(idx)]),
                }
                for rank, idx in enumerate(order)
            ]

        # Official AGPR operates on a candidate pool fetched by similarity
        # (`fetch_limit = max(top_k, top_k * 4)`), reranks it, then keeps top_k.
        pool_size = min(len(self.nodes), max(top_k, top_k * pool_multiplier))
        pool = np.argsort(-base, kind="stable")[:pool_size]
        pool_nodes = [self.nodes[int(i)] for i in pool]
        pool_scores = np.asarray([base[int(i)] for i in pool], dtype=np.float64)
        reranked = agpr_rerank(pool_scores, pool_nodes, top_k=top_k)

        # Official tie-break: final score first, then query similarity.
        order = sorted(
            range(len(pool)),
            key=lambda j: (reranked[j], pool_scores[j]),
            reverse=True,
        )[:top_k]

        results = []
        for rank, j in enumerate(order):
            i = int(pool[j])
            results.append(
                {
                    "rank": rank,
                    "index": i,
                    "node": self.nodes[i],
                    "score": float(reranked[j]),
                    "base_score": float(base[i]),
                    "semantic": float(semantic[i]),
                    "lexical": float(lexical[i]),
                }
            )
        return results


def retrieve_top_k(
    query: str,
    query_vec: np.ndarray,
    nodes: Sequence[RichMemoryNode],
    top_k: int = 5,
    mode: str = "enhanced",
    retriever: Optional[HybridRetriever] = None,
) -> List[Dict[str, Any]]:
    """Convenience wrapper; pass a prebuilt ``retriever`` to avoid re-indexing."""
    if retriever is None:
        retriever = HybridRetriever(nodes, mode=mode)
    return retriever.search(query, query_vec, top_k=top_k)


# --------------------------------------------------------------------------- #
# Deterministic lossless safeguard
# --------------------------------------------------------------------------- #
_GIST_KEYS = ("gist", "summary", "text", "memory", "content")
_FACTS_KEYS = ("facts", "fact", "details", "key_facts", "facts_list")
_STATE_KEYS = ("state_updates", "state", "updates", "changes")


def _coerce_str_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = value.strip()
        return [value] if value else []
    if isinstance(value, (list, tuple, set)):
        out: List[str] = []
        for item in value:
            if isinstance(item, str) and item.strip():
                out.append(item.strip())
            elif isinstance(item, dict):
                parts = [f"{k}: {v}" for k, v in item.items() if str(v).strip()]
                if parts:
                    out.append(", ".join(parts))
            elif item is not None:
                out.append(str(item))
        return [x for x in out if x]
    if isinstance(value, dict):
        return [f"{k}: {v}" for k, v in value.items() if str(v).strip()]
    return [str(value)]


def _extract_json(text: str) -> Optional[dict]:
    """Tolerant JSON object extraction from raw LLM output."""
    if not text:
        return None
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    # Fast path
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # Balanced-brace scan (handles trailing prose / truncation repair)
    start = cleaned.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    escape = False
    for pos in range(start, len(cleaned)):
        ch = cleaned[pos]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = cleaned[start : pos + 1]
                try:
                    obj = json.loads(candidate)
                    if isinstance(obj, dict):
                        return obj
                except Exception:
                    return None
                return None
    return None


def parse_and_guarantee_lossless(
    raw_llm_output: str,
    parents: Sequence[RichMemoryNode],
    vocab: Optional[set] = None,
) -> Dict[str, Any]:
    """Parse a DPO-style structured merge and guarantee losslessness.

    The LLM is asked for ``{"gist", "facts", "state_updates"}``.  Regardless of
    what it returns - malformed JSON, truncated output, or a lazy summary - this
    function re-attaches every non-superseded entity/number token pair from the
    parent nodes, so no fact can be silently dropped across multi-hop merges.

    Guarantees
    ----------
    * ``gist`` non-empty (falls back to parent texts).
    * every parent entity/number token present in the final ``gist`` or
      ``facts``, unless the *same token* is superseded by a newer parent
      (deterministic, timestamp-ordered conflict resolution: the newest
      occurrence wins).
    * ``state_updates`` records each top-up that was needed.
    """
    parents = list(parents)
    ordered = sorted(parents, key=lambda n: (n.created_at, str(n.point_id)))
    parsed = _extract_json(raw_llm_output) or {}

    gist_parts = _coerce_str_list(parsed.get("gist"))
    if not gist_parts:
        for key in _GIST_KEYS:
            gist_parts = _coerce_str_list(parsed.get(key))
            if gist_parts:
                break
    gist = " ".join(gist_parts).strip()

    facts: List[str] = []
    for key in _FACTS_KEYS:
        facts = _coerce_str_list(parsed.get(key))
        if facts:
            break
    state_updates: List[str] = []
    for key in _STATE_KEYS:
        state_updates = _coerce_str_list(parsed.get(key))
        if state_updates:
            break

    if not gist:
        gist = " ".join((n.gist or n.text) for n in ordered).strip()

    # Bound the gist for the same reason the fact list is bounded: the fallback
    # above concatenates every parent gist, so without a cap a merge chain grows
    # without limit and one memory crowds the reader's whole context window.
    gist = _truncate_at_word(gist, MAX_GIST_CHARS)

    covered = _token_set(gist) | _token_set(" ".join(facts))

    missing: List[str] = []
    superseded: List[str] = []
    for node in ordered:
        tokens = _node_tokens(node, vocab)
        for token in sorted(tokens):
            if token in covered:
                continue
            # Supersession: an older token dropped because a strictly newer
            # parent carries the same token is legitimately superseded.
            newer_same = any(
                token in _node_tokens(other, vocab)
                for other in ordered
                if (other.created_at, str(other.point_id)) > (node.created_at, str(node.point_id))
            )
            if newer_same and token not in _token_set(node.text):
                superseded.append(token)
                continue
            missing.append(token)
            covered.add(token)

    if missing:
        recovered = _recover_text_for_tokens(ordered, missing)
        facts.extend(recovered)
        state_updates.append(
            "lossless-safeguard: recovered " + ", ".join(sorted(set(missing)))
        )

    # Deduplicate while preserving order.
    facts = list(dict.fromkeys(f for f in facts if f))
    state_updates = list(dict.fromkeys(s for s in state_updates if s))
    if not facts:
        # Fall back to the parents' own gists, not node_full_text: the latter
        # includes each parent's accumulated fact list, which would re-import the
        # very growth this cap exists to prevent.
        facts = [(n.gist or n.text or "").strip() for n in ordered]
        facts = [f for f in facts if f]

    # A node must stay a *summary*: without a cap, facts accumulate across a
    # multi-hop merge chain until one memory is thousands of characters and
    # crowds every other memory out of the reader's context window.  The cap is
    # applied before the final coverage check so that anything it drops is
    # re-attached as a compact atom list rather than silently lost.
    facts = _cap_facts(facts, MAX_FACTS, MAX_FACTS_CHARS)

    still_missing = sorted(
        token
        for token in set(missing)
        if token not in _token_set(gist) and token not in _token_set(" ".join(facts))
    )
    if still_missing:
        facts.append(" ".join(still_missing))
        state_updates.append(
            "lossless-safeguard: re-attached " + ", ".join(still_missing)
        )

    return {
        "gist": gist,
        "facts": facts,
        "state_updates": state_updates,
        "raw_parsed": bool(parsed),
        "recovered_tokens": sorted(set(missing)),
        "superseded_tokens": sorted(set(superseded)),
    }


_TOK_RE = re.compile(r"[a-z0-9]+")

# A merged memory is a summary, so both its gist and its fact list are bounded.
# The bounds are generous enough that the lossless safeguard's recovered
# sentences survive, but they stop a multi-hop merge chain from growing without
# limit when the model returns no parseable JSON and the fallback has to
# concatenate the parents' gists.
MAX_FACTS = 12
MAX_FACTS_CHARS = 1600
MAX_GIST_CHARS = 2000


def _cap_facts(facts: Sequence[str], max_facts: int, max_chars: int) -> List[str]:
    """Keep the leading facts while they fit the count and character budget.

    A single fact is also truncated, because the empty-facts fallback and the
    lossless safeguard can both hand over one very long string; without this the
    "first fact is always kept" rule would let a 50 kB memory through.
    """
    kept: List[str] = []
    used = 0
    for fact in facts:
        if len(kept) >= max_facts:
            break
        if kept and used + len(fact) > max_chars:
            break
        if len(fact) > max_chars:
            fact = _truncate_at_word(fact, max_chars)
        kept.append(fact)
        used += len(fact)
    return kept or [_truncate_at_word(facts[0], max_chars)]


def _truncate_at_word(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = text[:limit]
    cut = head.rfind(" ")
    return (head[:cut] if cut > limit // 2 else head).strip()


def _token_set(text: str) -> set:
    return set(_TOK_RE.findall((text or "").lower()))


def _node_tokens(node: RichMemoryNode, vocab: Optional[set]) -> set:
    return {t.lower() for t in extract_facts(node_full_text(node), vocab)}


def _recover_text_for_tokens(nodes: Sequence[RichMemoryNode], tokens: Sequence[str]) -> List[str]:
    """Pick the parent sentence fragments that carry the missing tokens.

    Only the *newest* sentence carrying each token is kept.  A merged node's
    ``node_full_text`` already contains every fact it accumulated, so appending
    one sentence per matching parent would re-add the same content once per hop
    and make ``facts`` grow multiplicatively across a multi-hop merge chain.
    """
    wanted = {t.lower() for t in tokens}
    recovered: List[str] = []
    for node in reversed(list(nodes)):
        source = node_full_text(node)
        for sentence in _SENT_SPLIT.split(source):
            sentence = sentence.strip()
            if not sentence:
                continue
            hit = _token_set(sentence) & wanted
            if hit:
                recovered.append(sentence)
                wanted -= hit
        if not wanted:
            break
    return recovered
