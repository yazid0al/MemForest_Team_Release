"""Step 2 -- local LLM-as-a-Judge (Qwen2.5-7B-Instruct 4-bit) semantic grading.

Grades every regenerated prediction as CORRECT / WRONG *semantically*, so the
distortion baked into token-overlap F1 can be quantified directly:

* ``Token-Overlap False Positive`` = judge says WRONG while ``0.20 <= F1 < 1.0``
  and ``EM == 0`` (credit earned purely from surface word overlap).
* ``Under-Scored True Positive``   = judge says CORRECT while ``F1 < 1.0``
  (right answer, penalised by exact-match token comparison).

Greedy decoding, so the pass is deterministic and reproducible. Output goes to
the session folder only.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List

import audit_common as A

BENCH = A.BENCH
RT = A.RT
OUT = A.SESSION / "judged"
OUT.mkdir(parents=True, exist_ok=True)

JUDGE_SYSTEM = (
    "You are a strict but fair grader that compares a system answer against a "
    "reference answer."
)

JUDGE_TEMPLATE = """Question: {question}
Reference answer: {gold}
System answer: {pred}

Decide whether the system answer is semantically CORRECT, i.e. it conveys the
same key fact as the reference answer: the same entity, place, date, number,
duration or value, even if the wording, format or level of detail differs.

Rules:
- A longer or more precise answer that still contains the reference fact is
  CORRECT (for example an exact timestamp where the reference gives only the day,
  or a full date where the reference gives only the year).
- An answer that shares only generic words but gets the key entity, date or
  number wrong is WRONG.
- A different person, place, date or number than the reference is WRONG.
- The answer "No information available" is always WRONG.

Reply with exactly one word: CORRECT or WRONG.
Verdict:"""

VERDICT_RE = re.compile(r"\b(CORRECT|WRONG|INCORRECT|TRUE|FALSE)\b", re.IGNORECASE)

_NEG = {"WRONG", "INCORRECT", "FALSE"}


def parse_verdict(raw: str) -> str:
    match = VERDICT_RE.search(raw or "")
    if not match:
        return "WRONG"
    word = match.group(1).upper()
    return "WRONG" if word in _NEG else "CORRECT"


def out_path(bench: str, sid: str) -> Path:
    return OUT / f"judged_{bench}__{sid}.json"


def run(force: bool = False) -> None:
    samples = A.build_samples()

    todo = []
    for bench, group in samples.items():
        for sample in group:
            if out_path(bench, sample.sid).exists() and not force:
                continue
            todo.append((bench, sample))
    if not todo:
        print("[judge] everything already graded", flush=True)
        return

    rows_by_sample: Dict[str, List[Dict[str, Any]]] = {}
    index: List[tuple] = []
    for bench, sample in todo:
        preds = json.loads((A.SESSION / "preds" / f"preds_{bench}__{sample.sid}.json").read_text(encoding="utf-8"))
        rows_by_sample[f"{bench}__{sample.sid}"] = preds
        for i in range(len(preds)):
            index.append((bench, sample.sid, i))

    # Build prompts with the real tokenizer (render_chat_prompt needs it).
    model, tokenizer = RT.load_llm_4bit(model_name=A.READER_MODEL)
    prompts = [
        RT.render_chat_prompt(
            tokenizer,
            JUDGE_SYSTEM,
            JUDGE_TEMPLATE.format(
                question=rows_by_sample[f"{b}__{s}"][i]["question"],
                gold=rows_by_sample[f"{b}__{s}"][i]["gold"],
                pred=rows_by_sample[f"{b}__{s}"][i]["pred"],
            ),
        )
        for (b, s, i) in index
    ]
    print(f"[judge] {len(prompts)} verdicts to generate ({len(todo)} samples)", flush=True)

    raws = RT.batched_generate(
        model, tokenizer, prompts,
        batch_size=12, do_sample=False, max_new_tokens=8,
        max_prompt_tokens=1536, token_budget=4096,
        progress_desc="judge",
    )
    RT.unload_llm(model, tokenizer)

    for (b, s, i), raw in zip(index, raws):
        rows_by_sample[f"{b}__{s}"][i]["judge_raw"] = (raw or "").strip()
        rows_by_sample[f"{b}__{s}"][i]["judge"] = parse_verdict(raw)

    for bench, sample in todo:
        key = f"{bench}__{sample.sid}"
        rows = rows_by_sample[key]
        A.dump_json(out_path(bench, sample.sid), rows)
        correct = sum(1 for r in rows if r["judge"] == "CORRECT")
        print(
            f"[judge] {key}: {correct}/{len(rows)} CORRECT "
            f"({100 * correct / max(1, len(rows)):.1f}%)",
            flush=True,
        )
    print("[judge] done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    run(parser.parse_args().force)
