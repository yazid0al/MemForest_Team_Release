"""Local model runtime for the Enhanced MemForest pipeline.

The official MemForest release calls the OpenAI API.  This machine has no API
budget, so the LLM and embedding backends are substituted with local models:

* embedding : ``BAAI/bge-large-en-v1.5``  (official uses ``text-embedding-3-small``)
* generation: ``Qwen/Qwen2.5-3B-Instruct`` loaded in 4-bit NF4 with bf16 compute
* reader    : optionally ``Qwen/Qwen2.5-7B-Instruct`` (same 4-bit NF4 recipe) for
  reader-only re-evaluation of already-saved stores

Academic parity therefore applies to the clustering / pruning mathematics
(imported verbatim from the official ``MemForest.py``) and to the official
summarisation prompt, not to the proprietary model backend.

Everything here is written for a 16 GB RAM / 8 GB VRAM budget: 4-bit
quantisation, ``low_cpu_mem_usage=True``, bf16 compute and explicit unloading.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from memforest_core import (
    ARTIFACTS,
    OFFICIAL_PROMPT_TEMPLATE,
    RichMemoryNode,
    parse_memory_time,
)

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
EMBED_MODEL_NAME = "BAAI/bge-large-en-v1.5"
LLM_MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
LLM_LOCAL_DIR = ARTIFACTS.parent / "models" / "Qwen2.5-3B-Instruct"
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

# Reader-only re-evaluation can swap in a stronger local reader without touching
# the compressed stores.  ``Qwen2.5-7B-Instruct`` is the paper's larger reader;
# it is staged under ``models/`` exactly like the 3B model.
READER_MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
READER_LOCAL_DIR = ARTIFACTS.parent / "models" / "Qwen2.5-7B-Instruct"

# --------------------------------------------------------------------------- #
# Qwen3.5-4B MemForest SFT+DPO compressor (isolated experiment)
# --------------------------------------------------------------------------- #
# ``Abdulmjeedk/Qwen3.5-4B-MemForest-SFT-DPO`` is a PEFT LoRA adapter repo, not a
# merged checkpoint: ``dpo/adapter_model.safetensors`` (r=16, alpha=16) targets
# ``model.language_model.layers.*`` of ``unsloth/Qwen3.5-4B``.  That base is a
# hybrid linear-attention + vision model (``Qwen3_5ForConditionalGeneration``,
# ``model_type=qwen3_5``) and needs ``transformers>=5``; the main pipeline venv
# pins 4.46.3, so this compressor is loaded from a separate interpreter
# (``.venv_qwen35``) that carries the 5.x stack.
COMPRESSOR_MODEL_NAME = "unsloth/Qwen3.5-4B"
COMPRESSOR_REVISION = "3764fa359b9082ea5a1e4a5e3ac3aaf6e9671636"
COMPRESSOR_LOCAL_DIR = ARTIFACTS.parent / "models" / "Qwen3.5-4B"
COMPRESSOR_ADAPTER_REPO = "Abdulmjeedk/Qwen3.5-4B-MemForest-SFT-DPO"
COMPRESSOR_ADAPTER_SUBFOLDER = "dpo"
COMPRESSOR_ADAPTER_LOCAL_DIR = ARTIFACTS.parent / "models" / "Qwen3.5-4B-MemForest-SFT-DPO-dpo"
COMPRESSOR_MODEL_CLASS = "Qwen3_5ForConditionalGeneration"

# Compression runs tens of thousands of short merge generations.  Left-padded
# batches make decode cost scale with the widest prompt in the batch, so the
# planner groups prompts by length and this budget decides how many fit in one
# step.  24k keeps the padded prefill well under the 8 GB card's limit while
# cutting the number of steps by roughly a third versus the 8k default.
COMPRESS_TOKEN_BUDGET = 24576


def resolve_llm_path(model_name: Optional[str] = None) -> str:
    """Prefer the locally staged snapshot so stages 02-05 never hit the network.

    ``model_name`` may be a Hugging Face repo id (``Qwen/Qwen2.5-7B-Instruct``)
    or an explicit directory.  A repo id whose last path segment matches a
    directory under ``models/`` resolves to that local snapshot; anything else
    is passed through so ``from_pretrained`` downloads and caches it.
    """
    if model_name:
        candidate = Path(model_name)
        if candidate.is_dir():
            return str(candidate)
        local = ARTIFACTS.parent / "models" / candidate.name
        if (local / "config.json").exists():
            return str(local)
        return model_name
    return str(LLM_LOCAL_DIR) if (LLM_LOCAL_DIR / "config.json").exists() else LLM_MODEL_NAME

# --------------------------------------------------------------------------- #
# Default (baseline) summarisation prompt -- taken verbatim from the official
# release so the Baseline pipeline is a 1:1 reproduction.
# --------------------------------------------------------------------------- #
BASELINE_PROMPT_TEMPLATE = OFFICIAL_PROMPT_TEMPLATE


def build_baseline_summary_prompt(older: RichMemoryNode, newer: RichMemoryNode) -> str:
    """Exact official prompt construction from `summarize_memory`."""
    return BASELINE_PROMPT_TEMPLATE.format(
        older.text,
        older.timestamp_text,
        newer.text,
        newer.timestamp_text,
    )


# --------------------------------------------------------------------------- #
# Enhanced / DPO structured-lossless merge prompt
# --------------------------------------------------------------------------- #
LOSSless_SYSTEM_PROMPT = (
    "You are MemForest-Lossless, a memory compression engine for long-term "
    "conversational agents. You merge several memory entries into ONE compact "
    "JSON object.\n"
    "ABSOLUTE RULES:\n"
    "1. Never drop, generalise away or paraphrase out any named entity, proper "
    "noun, number, date, time, duration, quantity, money amount or place name. "
    "Every one of them must survive verbatim in the output.\n"
    "2. Resolve relative time expressions (\"last June\", \"two months ago\") into "
    "absolute dates using the timestamp attached to the entry that contains "
    "them.\n"
    "3. Merge duplicate information once. If two entries conflict about the same "
    "attribute, keep the value from the newest entry and record the change in "
    "\"state_updates\".\n"
    "4. The total output must stay within the combined length of the inputs.\n"
    "5. Output ONLY the JSON object. No prose, no markdown fences, no reasoning.\n"
    "JSON SCHEMA:\n"
    '{"gist": "<one coherent paragraph summary>", '
    '"facts": ["<atomic fact sentence, entities/numbers/dates intact>", "..."], '
    '"state_updates": ["<date> <attribute>: <old value> -> <new value>"]}'
)

LOSSless_USER_TEMPLATE = """Memory entries to merge (oldest first):

{entries}

Produce the merged JSON object now."""


def build_structured_merge_prompt(parents: Sequence[RichMemoryNode]) -> str:
    """Prompt used for the Enhanced (DPO) merge. Shared by 01/02/03."""
    ordered = sorted(parents, key=lambda n: (n.created_at, str(n.point_id)))
    blocks = []
    for i, node in enumerate(ordered, start=1):
        blocks.append(
            f"[Entry {i}] timestamp: {node.timestamp_text}\n{node.text}"
        )
    return LOSSless_USER_TEMPLATE.format(entries="\n\n".join(blocks))


def render_chat_prompt(tokenizer: Any, system: Optional[str], user: str) -> str:
    messages: List[Dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        **CHAT_TEMPLATE_KWARGS,
    )


# Extra keyword arguments forwarded to ``apply_chat_template``.  The Qwen3.5
# compressor is a hybrid reasoning model whose template emits a `` thinking``
# block unless ``enable_thinking=False`` is passed; the merge task needs the
# JSON answer directly, so stage 03 sets this to ``{"enable_thinking": False}``.
# Qwen2.5 templates ignore the unused key, so the default stays empty.
CHAT_TEMPLATE_KWARGS: Dict[str, Any] = {}


def build_dpo_pair_prompt(tokenizer: Any, parents: Sequence[RichMemoryNode]) -> str:
    """The exact string stored as ``prompt`` in ``dpo_train.jsonl``."""
    return render_chat_prompt(
        tokenizer, LOSSless_SYSTEM_PROMPT, build_structured_merge_prompt(parents)
    )


def build_qa_reader_prompt(question: str, memories: Sequence[str]) -> str:
    if memories:
        joined = "\n".join(f"- {m}" for m in memories)
    else:
        joined = "(no memories retrieved)"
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
        "- Reply with the shortest exact answer: a date, name, place, number or "
        "short phrase. Never repeat the question, the recording date or any "
        "explanation.\n"
        "Answer:"
    )


QA_SYSTEM_PROMPT = (
    "You are a precise question-answering assistant. Answer only from the "
    "provided memories and never invent details."
)


# --------------------------------------------------------------------------- #
# LoCoMo dataset preparation (shared by stages 01 and 04)
# --------------------------------------------------------------------------- #
LOCOMO_PATH = ARTIFACTS / "locomo10.json"
LOCOMO_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"

DEFAULT_INDICES = [0, 1, 2]


def ensure_dataset() -> List[dict]:
    if not LOCOMO_PATH.exists():
        import urllib.request

        print(f"[data] downloading {LOCOMO_URL}")
        LOCOMO_PATH.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(LOCOMO_URL, timeout=120) as resp, open(LOCOMO_PATH, "wb") as fh:
            fh.write(resp.read())
    with open(LOCOMO_PATH, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    print(f"[data] locomo10.json loaded: {len(data)} conversations")
    return data


def session_keys(conversation: Dict[str, Any]) -> List[str]:
    keys = [
        k
        for k in conversation
        if k.startswith("session_") and not k.endswith("_date_time")
    ]
    return sorted(keys, key=lambda k: int(k.split("_")[1]))


def parse_session_datetime(raw: str) -> datetime:
    dt = parse_memory_time({"timestamp": raw})
    return dt


def build_turns(sample: dict, skim: Optional[int] = None) -> List[Dict[str, Any]]:
    """Flatten a LoCoMo conversation into one memory entry per dialogue turn."""
    conversation = sample["conversation"]
    speaker_a = conversation.get("speaker_a", "SpeakerA")
    speaker_b = conversation.get("speaker_b", "SpeakerB")

    turns: List[Dict[str, Any]] = []
    for skey in session_keys(conversation):
        raw_dt = conversation.get(f"{skey}_date_time", "")
        created_at = parse_session_datetime(raw_dt)
        session_no = int(skey.split("_")[1])
        for pos, turn in enumerate(conversation.get(skey, []) or []):
            text = (turn.get("text") or "").strip()
            if not text:
                continue
            turns.append(
                {
                    "dia_id": turn.get("dia_id") or f"D{session_no}:{pos + 1}",
                    "speaker": turn.get("speaker") or speaker_a,
                    "text": text,
                    "timestamp_text": raw_dt,
                    "created_at": created_at,
                    "session": session_no,
                    "sample_id": sample.get("sample_id", ""),
                    "speaker_a": speaker_a,
                    "speaker_b": speaker_b,
                }
            )
    turns.sort(key=lambda t: (t["created_at"], t["session"], t["dia_id"]))
    if skim:
        turns = turns[:skim]
    return turns


def nonadversarial_qa(sample: dict) -> List[dict]:
    """All QA rows whose category is not the adversarial one (``"5"``)."""
    return [q for q in sample.get("qa", []) if str(q.get("category")) != "5"]


def speaker_names(samples: Any) -> set:
    """Conversation participant names, for one sample or many."""
    if isinstance(samples, dict):
        if "conversation" in samples:
            samples = [samples]
        else:
            samples = list(samples.values())
    names: set = set()
    for sample in samples:
        conversation = sample.get("conversation", {}) if isinstance(sample, dict) else {}
        for key in ("speaker_a", "speaker_b"):
            value = conversation.get(key)
            if isinstance(value, str) and value.strip():
                names.add(value.strip())
    return names


def speaker_prefixes(samples: Any, length: int = 3) -> set:
    """Lower-case prefixes of participant names.

    Participants address each other by nickname ("Mel" for Melanie, "Caro" for
    Caroline).  Those nicknames are metadata, not extracted facts, and would
    otherwise dominate the atom set.  Matching on a short prefix removes the
    nicknames without needing a name list.
    """
    return {name[:length].lower() for name in speaker_names(samples) if len(name) >= length}


def is_speaker_token(token: str, prefixes: set) -> bool:
    lowered = token.lower()
    if len(lowered) < 2:
        return True  # stray initials such as "K" or "R" carry no fact
    return any(lowered.startswith(prefix) for prefix in prefixes)


def make_nodes(turns: Sequence[Dict[str, Any]], idx: int, embedder: "Embedder") -> List[RichMemoryNode]:
    """One ``RichMemoryNode`` per dialogue turn, gist-embedded."""
    texts = [t["text"] for t in turns]
    vectors = embedder.encode(texts)
    nodes: List[RichMemoryNode] = []
    for turn, vec in zip(turns, vectors):
        nodes.append(
            RichMemoryNode(
                point_id=turn["dia_id"],
                user_id=f"locomo_conv_{idx}",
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


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
def set_env() -> None:
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


# --------------------------------------------------------------------------- #
# Embedder
# --------------------------------------------------------------------------- #
class Embedder:
    def __init__(self, model_name: str = EMBED_MODEL_NAME, device: str = "cuda", batch_size: int = 32) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_name, device=device)
        self.dim = int(self.model.get_sentence_embedding_dimension())

    def encode(self, texts: Sequence[str], is_query: bool = False) -> np.ndarray:
        if len(texts) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        payload = list(texts)
        if is_query:
            payload = [BGE_QUERY_INSTRUCTION + t for t in payload]
        vectors = self.model.encode(
            payload,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def encode_one(self, text: str, is_query: bool = False) -> np.ndarray:
        return self.encode([text], is_query=is_query)[0]

    def unload(self) -> None:
        if self.model is None:
            return
        del self.model
        self.model = None
        from memforest_core import free_memory

        free_memory()


# --------------------------------------------------------------------------- #
# 4-bit causal LM
# --------------------------------------------------------------------------- #
def load_llm_4bit(
    model_name: Optional[str] = None,
    adapter_path: Optional[str] = None,
    gradient_checkpointing: bool = False,
    model_class: Optional[str] = None,
    revision: Optional[str] = None,
    adapter_subfolder: Optional[str] = None,
):
    """Load the instruct model in 4-bit NF4 with bf16 compute on a single GPU.

    ``model_class`` selects a non-default ``transformers`` auto class.  The
    Qwen3.5-4B MemForest compressor is a hybrid linear-attention + vision model
    whose text weights live under ``model.language_model.*``, so it must be
    loaded with ``Qwen3_5ForConditionalGeneration`` (the plain
    ``AutoModelForCausalLM`` path would look for ``model.layers.*`` and miss
    every adapter target).  ``adapter_subfolder`` selects the PEFT adapter
    directory inside a multi-adapter repo (``dpo`` / ``sft``).
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    model_name = resolve_llm_path(model_name)

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=False, revision=revision
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    if model_class:
        import transformers

        auto_cls = getattr(transformers, model_class)
    else:
        auto_cls = AutoModelForCausalLM

    model = auto_cls.from_pretrained(
        model_name,
        quantization_config=quantization_config,
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=False,
        revision=revision,
    )

    if adapter_path:
        from peft import PeftModel

        # Keep the adapter attached instead of `merge_and_unload()`: merging LoRA
        # into 4-bit NF4 weights is lossy and degenerates generation into
        # repeated punctuation (PEFT warns about exactly this).  The unmerged
        # adapter produces the correct structured JSON.
        #
        # A local adapter directory is preferred over the Hub repo id: the
        # multi-adapter repo needs a `subfolder`, and resolving it locally keeps
        # the run offline and avoids the Hub's `.bin` fallback probe.
        local_adapter = Path(adapter_path)
        if not local_adapter.exists() and adapter_path == COMPRESSOR_ADAPTER_REPO:
            if COMPRESSOR_ADAPTER_LOCAL_DIR.exists():
                local_adapter = COMPRESSOR_ADAPTER_LOCAL_DIR
        if local_adapter.exists():
            model = PeftModel.from_pretrained(
                model, str(local_adapter), is_trainable=False
            )
        else:
            model = PeftModel.from_pretrained(
                model, adapter_path, is_trainable=False, subfolder=adapter_subfolder
            )

    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    model.eval()
    return model, tokenizer


def _clean_generation(text: str) -> str:
    text = text.strip()
    if "```" in text:
        parts = text.split("```")
        # Prefer the largest fenced block; JSON merges never contain fences.
        best = max(parts, key=len)
        if best.strip():
            text = best
    return text.strip()


PROMPT_TAIL_TOKENS = 64


def _encode_prompt(
    text: str, tokenizer: Any, max_prompt_tokens: int, tail_tokens: int = PROMPT_TAIL_TOKENS
) -> List[int]:
    """Tokenise ``text``, trimming the middle if it overflows ``max_prompt_tokens``.

    Every prompt ends with the task cue - the chat template's assistant turn plus
    "Answer:" / "JSON:".  A plain left-to-right truncation can delete exactly that
    cue, after which the model keeps writing the memory text instead of answering
    it.  Overflow therefore drops the middle of the prompt and always keeps the
    final ``tail_tokens``.
    """
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= max_prompt_tokens:
        return ids
    tail_tokens = min(tail_tokens, max_prompt_tokens)
    return ids[: max_prompt_tokens - tail_tokens] + ids[-tail_tokens:]


def _plan_batches(
    id_lists: Sequence[Sequence[int]], batch_size: int, token_budget: int
) -> List[List[int]]:
    """Group prompt indices into batches bounded by ``batch_size`` **and** total tokens.

    A prefill's activation memory scales with padded length times batch size, so a
    fixed batch size alone can push an 8 GB card into driver paging once prompts
    grow long.  Capping each batch's total token count keeps steps uniform.

    Prompts are visited shortest-first so that each batch pads to a width close to
    its own members' lengths.  Left-padding every row to the widest prompt in the
    batch makes decode cost scale with that width, so mixing a 1,100-token prompt
    into a batch of 200-token prompts wastes most of the step; grouping by length
    keeps the padded width near the batch's real content.  The returned index
    lists are sorted, so callers still receive outputs in their original order.
    """
    order = sorted(range(len(id_lists)), key=lambda i: len(id_lists[i]))
    batches: List[List[int]] = []
    current: List[int] = []
    current_width = 0
    for index in order:
        width = len(id_lists[index])
        over_size = len(current) >= batch_size
        over_tokens = bool(current) and (current_width + width) * (len(current) + 1) > token_budget
        over_width = width > 0 and current_width * (len(current) + 1) > token_budget
        if current and (over_size or over_tokens or over_width):
            batches.append(sorted(current))
            current, current_width = [], 0
        current.append(index)
        current_width = max(current_width, width)
    if current:
        batches.append(sorted(current))
    return batches


def batched_generate(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    batch_size: int = 8,
    max_new_tokens: int = 384,
    do_sample: bool = False,
    temperature: float = 1.0,
    progress_desc: Optional[str] = None,
    max_prompt_tokens: int = 3072,
    token_budget: Optional[int] = None,
) -> List[str]:
    """Left-padded batched greedy generation with bf16 autocast.

    ``token_budget`` caps the padded token count of one batch (see
    ``_plan_batches``); the 7B reader lowers it to 4096 so a prefill cannot push
    an 8 GB card past its limit.  Each batch releases its activations and the
    CUDA caching allocator before the next one starts.  ``None`` resolves to the
    module-level ``COMPRESS_TOKEN_BUDGET`` at call time, so a caller can lower it
    for a heavier compressor without rebinding the function default.
    """
    import gc

    import torch
    from tqdm import tqdm

    if token_budget is None:
        token_budget = COMPRESS_TOKEN_BUDGET

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    id_lists = [_encode_prompt(p, tokenizer, max_prompt_tokens) for p in prompts]
    plan = _plan_batches(id_lists, batch_size, token_budget)
    outputs: List[Optional[str]] = [None] * len(prompts)
    iterator: Any = plan
    if progress_desc:
        iterator = tqdm(plan, desc=progress_desc, unit="batch")

    generate_kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "repetition_penalty": 1.05,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if do_sample:
        generate_kwargs["temperature"] = temperature
        generate_kwargs["top_p"] = 0.9
    else:
        # Qwen's generation_config sets these; clearing them keeps greedy decoding
        # warning-free and fully deterministic.
        generate_kwargs["temperature"] = None
        generate_kwargs["top_p"] = None
        generate_kwargs["top_k"] = None

    for rows in iterator:
        width = max(len(id_lists[i]) for i in rows)
        input_ids = torch.full(
            (len(rows), width), tokenizer.pad_token_id, dtype=torch.long
        )
        attention_mask = torch.zeros((len(rows), width), dtype=torch.long)
        for slot, index in enumerate(rows):
            ids = id_lists[index]
            input_ids[slot, width - len(ids) :] = torch.tensor(ids, dtype=torch.long)
            attention_mask[slot, width - len(ids) :] = 1
        encoded = {
            "input_ids": input_ids.to("cuda"),
            "attention_mask": attention_mask.to("cuda"),
        }
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            generated = model.generate(**encoded, **generate_kwargs)
        decoded = tokenizer.batch_decode(
            generated[:, width:], skip_special_tokens=True
        )
        for slot, index in enumerate(rows):
            outputs[index] = _clean_generation(decoded[slot])
        del encoded, generated, decoded
        # Release the batch's activations and the caching allocator's blocks
        # before the next prefill, so peak VRAM stays flat across batches.
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    del generate_kwargs
    return [o or "" for o in outputs]


def unload_llm(model: Any, tokenizer: Any) -> None:
    from memforest_core import free_memory

    try:
        if hasattr(model, "disable_adapter"):
            model.disable_adapter()
    except Exception:
        pass
    free_memory(model, tokenizer)


# --------------------------------------------------------------------------- #
# Enhanced store construction (shared by 03_compress_enhanced.py)
# --------------------------------------------------------------------------- #
def initialize_from_uncompressed(store: Sequence[RichMemoryNode], embedder: "Embedder") -> Sequence[RichMemoryNode]:
    """Build dual vectors for the uncompressed starting point.

    ``gist_vec``  -> the memory text plus any explicit state updates
    ``facts_vec`` -> the atom-level fact text (verbatim sentences)
    """
    for node in store:
        node.gist_vec = embedder.encode_one(" ".join(p for p in (node.text, *node.state_updates) if p))
        node.facts_vec = embedder.encode_one(" ".join(p for p in (node.facts, node.gist, node.text) if p))
    return store


def merge_nodes(
    parents: Sequence[RichMemoryNode],
    parsed: Dict[str, Any],
    newer: RichMemoryNode,
    embedder: "Embedder",
) -> RichMemoryNode:
    """Build the merged node from the lossless parser output.

    Node identity follows the official `merge_pair_with_retry`: the *newer*
    parent keeps its ``point_id`` / ``timestamp_text`` / ``created_at``.
    """
    gist = parsed["gist"]
    facts: List[str] = parsed["facts"]
    state_updates: List[str] = parsed["state_updates"]

    gist_vec = embedder.encode_one(" ".join([gist, *state_updates]))
    facts_vec = embedder.encode_one(" ".join(facts) if facts else gist)

    merge_count = sum(p.merge_count for p in parents) + max(0, len(parents) - 1)
    return RichMemoryNode(
        point_id=newer.point_id,
        user_id=newer.user_id,
        text=gist,
        timestamp_text=newer.timestamp_text,
        created_at=newer.created_at,
        gist_vec=gist_vec,
        facts_vec=facts_vec,
        structured={"gist": gist, "facts": facts, "state_updates": state_updates},
        merge_count=merge_count,
        changed=True,
        turn_ids=list(dict.fromkeys(t for p in parents for t in p.turn_ids)),
    )


def json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=False)
