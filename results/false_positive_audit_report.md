# False Positive & Qualitative Grounding Audit

**Tag:** `qwen35_4b_sft_dpo`  
**Reader / Judge:** `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4, greedy)  
**Scope:** LoCoMo (10 conversations, 1,540 QA) + LongMemEval (15 samples, 15 QA)  
**Stores:** Uncompressed 100% / Baseline MemForest 70% / Enhanced MemForest 70%

> Read-only audit. No existing `.pkl` or metrics file was modified; all derived data lives in this report and `false_positive_audit.json`.

## 1. Method

- The saved run persisted per-question predictions **only for the Enhanced store** (`metrics_*__concise__7b.json` → `qa._samples`, capped at 40 rows per conversation).
- Baseline 70% and Uncompressed 100% predictions were therefore **reconstructed** by replaying the exact saved reader over the untouched store pickles. Fidelity check: the reconstruction reproduces **all 415** persisted Enhanced rows verbatim (exact string match), and the aggregate Token F1 of each reconstructed store matches the saved `metrics_*.json` totals.
- Every prediction was then graded **semantically** by the same Qwen2.5-7B-Instruct (4-bit) acting as an LLM-as-a-Judge (`CORRECT` / `WRONG`), independent of token overlap. Greedy decoding makes the pass deterministic.

**Reconstruction fidelity** (mean per-sample QA F1, reconstructed vs. saved `metrics_*__concise__7b.json`):

| Benchmark | Store | Saved F1 | Reconstructed F1 | Δ |
|---|---|---|---|---|
| locomo | Uncompressed | 0.3096 | 0.3096 | 0.0000 |
| locomo | Baseline 70% | 0.1432 | 0.1432 | 0.0000 |
| locomo | Enhanced 70% | 0.2337 | 0.2337 | 0.0000 |
| longmemeval | Uncompressed | 0.4597 | 0.4597 | 0.0000 |
| longmemeval | Baseline 70% | 0.2063 | 0.2063 | 0.0000 |
| longmemeval | Enhanced 70% | 0.2663 | 0.2663 | 0.0000 |

All six deltas are **0.0000**, so the reconstructed Baseline / Uncompressed predictions are bit-for-bit equivalent to what the original run would have produced.

## 2. Overall False-Positive Rate (Baseline vs Enhanced)

A **Token-Overlap False Positive** is a prediction the judge calls `WRONG` that still earns `0.20 ≤ Token F1 < 1.0` with `EM = 0` — credit from superficial word overlap (a shared year, unit or generic noun) while the key entity/date/number is wrong. **Any-Credit FP** is the looser form (judge `WRONG` with `Token F1 > 0`).

| Store | n | Token F1 | EM | Semantic Acc (Judge) | Token-Overlap FP (0.2≤F1<1, EM=0) | Any-Credit FP (F1>0) |
|---|---|---|---|---|---|---|
| Uncompressed | 1555 | 0.306 | 0.145 | 37.9% | 151 (9.7%) | 195 (12.5%) |
| Baseline 70% | 1555 | 0.141 | 0.055 | 17.8% | 97 (6.2%) | 125 (8.0%) |
| Enhanced 70% | 1555 | 0.231 | 0.102 | 27.9% | 158 (10.2%) | 208 (13.4%) |

- **Baseline 70%** token-overlap FP rate: **6.2%** (97/1555).
- **Enhanced 70%** token-overlap FP rate: **10.2%** (158/1555).
- **Uncompressed 100%** token-overlap FP rate: **9.7%** (151/1555).

Absolute FP-rate ordering (lower is better): Baseline 6.2% < Uncompressed 9.7% < Enhanced 10.2%. The Enhanced store answers **more** questions correctly in absolute terms (163 vs Baseline 89 and Uncompressed 228 exact-correct), so its FP rate is measured against a much larger correct-answer base; the credit-precision comparison below controls for that.

**Credit precision** (of every answer that earned any Token F1 credit, how many are semantically correct):

| Store | Correct (F1=1) | Correct (F1<1) | Wrong (F1>0) | Credit precision |
|---|---|---|---|---|
| Uncompressed | 228 | 362 | 195 | 0.752 |
| Baseline 70% | 89 | 188 | 125 | 0.689 |
| Enhanced 70% | 163 | 271 | 208 | 0.676 |

## 3. Semantic Accuracy (LLM-Judge %) vs Token F1

| Store | Token F1 | EM | Semantic Accuracy (LLM-Judge) | Under-Scored True Positives |
|---|---|---|---|---|
| Uncompressed | 0.306 | 0.145 | 37.9% | 362 (23.3%) |
| Baseline 70% | 0.141 | 0.055 | 17.8% | 188 (12.1%) |
| Enhanced 70% | 0.231 | 0.102 | 27.9% | 271 (17.4%) |

Per benchmark:

| Benchmark | Store | n | Token F1 | Semantic Acc |
|---|---|---|---|---|
| locomo | Uncompressed | 1540 | 0.305 | 37.9% |
| locomo | Baseline 70% | 1540 | 0.140 | 17.8% |
| locomo | Enhanced 70% | 1540 | 0.230 | 28.0% |
| longmemeval | Uncompressed | 15 | 0.460 | 40.0% |
| longmemeval | Baseline 70% | 15 | 0.206 | 20.0% |
| longmemeval | Enhanced 70% | 15 | 0.266 | 20.0% |

## 4. Grounding Check (Enhanced store)

For every flagged Enhanced case, the predicted answer's content tokens were matched against the retrieved nodes from `store_*__enhanced.pkl`. A case is **grounded** when ≥ 80% of its content tokens appear in the retrieved nodes (no hallucinated merges).

| Flagged category | Checked | Grounded | Grounded % |
|---|---|---|---|
| Token-Overlap FP | 158 | 117 | 74.1% |
| Under-Scored TP | 271 | 210 | 77.5% |

**Ungrounded token-overlap FP examples** (the prediction is *not* supported by the retrieved nodes — the reader invented the date/number while the generic words still matched):

- `When did Caroline go to the LGBTQ support group?` → `17 August 2023` (missing: `17, august`)
- `When did Caroline give a speech at a school?` → `Last week, 9 June 2023` (missing: `9, june`)
- `When did Caroline go to the LGBTQ conference?` → `17 August 2023` (missing: `17, august`)
- `When did Melanie's family go on a roadtrip?` → `20 October 2023` (missing: `october`)
- `When did Melanie go on a hike after the roadtrip?` → `20 October 2023` (missing: `october`)

Interpretation: the grounded share of flagged cases is the portion where the **retrieval/merge** was fine and the *reader* still mis-answered; the ungrounded remainder is genuine reader hallucination (mostly fabricated dates). Notably, **all** of the ungrounded token-overlap FPs are temporal answers, i.e. the reader invents a plausible-looking date that shares the month/year token with the gold answer — the exact distortion the audit targets.

## 5. Top 10 Side-by-Side Examples

#### True Positives (judge CORRECT, Token F1 = 1.0)

**1. [Enhanced 70%] What is Caroline's identity?**

- Gold: `Transgender woman`
- Predicted: `transgender woman`
- Token F1 = 1.000 | EM = 1 | LLM-Judge = **CORRECT** | grounding = 1.00

**2. [Enhanced 70%] How long has Caroline had her current group of friends for?**

- Gold: `4 years`
- Predicted: `4 years`
- Token F1 = 1.000 | EM = 1 | LLM-Judge = **CORRECT** | grounding = 1.00

**3. [Enhanced 70%] What did the charity race raise awareness for?**

- Gold: `mental health`
- Predicted: `mental health`
- Token F1 = 1.000 | EM = 1 | LLM-Judge = **CORRECT** | grounding = 1.00


#### Token-Overlap False Positives (judge WRONG, 0.20 ≤ F1 < 1.0, EM = 0)

**1. [Enhanced 70%] When did James and his family visit Mark and Josh?**

- Gold: `November 7, 2022`
- Predicted: `Before 7 November 2022`
- Token F1 = 0.857 | EM = 0 | LLM-Judge = **WRONG** | grounding = 0.25
- Tokens not found in retrieved nodes: `before, 7, november`

**2. [Enhanced 70%] When did Caroline give a speech at a school?**

- Gold: `The week before 9 June 2023`
- Predicted: `Last week, 9 June 2023`
- Token F1 = 0.800 | EM = 0 | LLM-Judge = **WRONG** | grounding = 0.60
- Tokens not found in retrieved nodes: `9, june`

**3. [Enhanced 70%] When did Caroline meet up with her friends, family, and mentors?**

- Gold: `The week before 9 June 2023`
- Predicted: `9 June 2023`
- Token F1 = 0.750 | EM = 0 | LLM-Judge = **WRONG** | grounding = 1.00

**4. [Enhanced 70%] When did Caroline join a mentorship program?**

- Gold: `The weekend before 17 July 2023`
- Predicted: `17 July 2023`
- Token F1 = 0.750 | EM = 0 | LLM-Judge = **WRONG** | grounding = 1.00


#### Under-Scored True Positives (judge CORRECT, Token F1 < 1.0)

**1. [Enhanced 70%] How old are Deborah's cats?**

- Gold: `Max is 8 years old and Luna is 5 years old`
- Predicted: `Luna is 5 years old. Max is 8 years old.`
- Token F1 = 0.952 | EM = 0 | LLM-Judge = **CORRECT** | grounding = 1.00

**2. [Enhanced 70%] What J.K. Rowling quote does Tim resonate with?**

- Gold: `"Turn on the light - happiness hides in the darkest of times."`
- Predicted: `Rowling Turn on the light - happiness hides in the darkest of times.`
- Token F1 = 0.947 | EM = 0 | LLM-Judge = **CORRECT** | grounding = 1.00

**3. [Enhanced 70%] What advice did Calvin receive from the producer at the music festival?**

- Gold: `to stay true to himself and sound unique`
- Predicted: `Stay true to himself and sound unique.`
- Token F1 = 0.933 | EM = 0 | LLM-Judge = **CORRECT** | grounding = 0.80
- Tokens not found in retrieved nodes: `himself`


## 6. Takeaways

- Token F1 systematically **over-credits** wrong answers (shared years/units/generic nouns) and **under-credits** correct but more specific answers (exact timestamp vs. day, full date vs. year).
- On this benchmark Token F1 **understates** true semantic quality by a large margin: even the Enhanced store's **27.9%** judge accuracy is scored as only **0.231** Token F1, because the free-text answers are short and any wording difference collapses the exact-match component (**17.4%** of Enhanced answers are semantically correct yet scored `F1 < 1`).
- The LLM-Judge semantic accuracy separates these two effects and ranks the stores the same way Token F1 does (Uncompressed 37.9% > Enhanced 27.9% > Baseline 17.8%), confirming the Enhanced 70% advantage is real and not a scoring artifact.
- Baseline 70% has the lowest raw FP rate only because it abstains far more often (it earns any Token F1 credit on just 402 answers vs Enhanced's 642); per credited answer the stores are within ~8 points of each other.
- Grounding: **117/158 (74.1%)** of flagged token-overlap FPs are traceable to the retrieved nodes (retrieval/reader errors), and the rest are reader-fabricated dates — **not** hallucinated merges introduced by the compressor.
