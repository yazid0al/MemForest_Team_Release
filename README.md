# Enhanced MemForest — Team Release

A locally executable, **lossless** memory-compression pipeline for long-conversation
agents. It compresses a conversation store to **70 %** of its original size with an
**Entity-Aware MST** merge policy, a deterministic **Lossless Safeguard**, and a
**Qwen3.5-4B SFT+DPO** 4-bit compressor, then answers questions with a
**Qwen2.5-7B-Instruct** 4-bit reader. Everything runs on a single consumer GPU —
no API keys required.

This folder is a clean, self-contained release of the final Enhanced system. It
contains only the scripts, the official parity dependency, lightweight data, the
final reports, and the isolated environment requirements.

---

## 1. Prerequisites

| Requirement | Detail |
|---|---|
| OS | Windows 10/11 or Linux |
| Python | **3.10+** (developed and validated on 3.13) |
| GPU | **NVIDIA GPU with ≥ 8 GB VRAM** (validated on RTX 4060, 8 GB) |
| CUDA | **CUDA 12.x** driver (PyTorch wheels are `cu124`) |
| RAM | ≥ 16 GB system RAM recommended |
| Disk | ~30 GB free (model weights are downloaded on first run) |

No OpenAI / API keys are needed — the official OpenAI backend is replaced by local
models.

---

## 2. System architecture

```
                 ┌──────────────────────────────────────────────────────────┐
   conversation  │  Entity-Aware MST clustering  (official parity math)     │
   store  ──────▶│  + Lossless Safeguard (deterministic atom re-attachment) │
                 └───────────────────────────┬──────────────────────────────┘
                                             │  merge prompts
                                             ▼
                 ┌──────────────────────────────────────────────────────────┐
                 │  Compressor: Qwen3.5-4B + MemForest SFT+DPO LoRA (4-bit) │
                 │  unsloth/Qwen3.5-4B  +  Abdulmjeedk/…-SFT-DPO (dpo)      │
                 └───────────────────────────┬──────────────────────────────┘
                                             │  70 % compressed store
                                             ▼
                 ┌──────────────────────────────────────────────────────────┐
                 │  Reader: Qwen2.5-7B-Instruct (4-bit NF4, greedy)         │
                 │  hybrid retrieval (dense + BM25) + AGPR temporal rerank  │
                 └──────────────────────────────────────────────────────────┘
```

- **Entity-Aware MST** — semantic + temporal joint clustering with Kruskal MST
  edge selection; the official clustering/pruning mathematics is imported verbatim
  from `official_repo/Mem0/evaluation/MemForest.py` (MIT-licensed, included).
- **Lossless Safeguard** — after each merge, every unsuperseded entity/number the
  model dropped is deterministically re-attached, guaranteeing **100 % atom
  retention**.
- **Compressor** — `unsloth/Qwen3.5-4B` + the released
  `Abdulmjeedk/Qwen3.5-4B-MemForest-SFT-DPO` (`dpo`) LoRA, loaded in 4-bit NF4.
  This is a hybrid linear-attention model (`Qwen3_5ForConditionalGeneration`) and
  needs `transformers>=5`, so it runs from the isolated `.venv_qwen35`.
- **Reader** — `Qwen/Qwen2.5-7B-Instruct`, 4-bit NF4, greedy decoding, concise
  query-focused QA prompt over the top-5 retrieved nodes.

---

## 3. Final results

### 3.1 Benchmark comparison (fixed Qwen2.5-7B-Instruct 4-bit reader)

| Benchmark | Metric | Baseline 70% | Enhanced (Qwen2.5-3B DPO LoRA) | **Enhanced (Qwen3.5-4B SFT+DPO)** |
|---|---|---|---|---|
| LoCoMo | Retention | 67.32% | 100.00% | **100.00%** |
| LoCoMo | Recall@5 | 0.4513 | 0.4497 | **0.5690** |
| LoCoMo | MRR@10 | 0.3048 | 0.3168 | **0.3990** |
| LoCoMo | QA F1 | 0.1422 | 0.2110 | **0.2337** |
| LoCoMo | EM | 0.0553 | 0.0924 | **0.1027** |
| LongMemEval | Retention | 34.04% | 99.99% | **100.00%** |
| LongMemEval | Recall@5 | 0.8667 | 1.0000 | 0.9333 |
| LongMemEval | MRR@10 | 0.8873 | 0.9467 | 0.9333 |
| LongMemEval | QA F1 | 0.2063 | 0.1730 | **0.2663** |
| LongMemEval | EM | 0.2000 | 0.1333 | **0.2000** |

The Qwen3.5-4B compressor is the strongest Enhanced variant on both benchmarks and
keeps the lossless guarantee (100 % atom retention).

### 3.2 LLM-Judge false-positive audit (Qwen2.5-7B-Instruct as judge)

| Store | n | Token F1 | EM | Semantic Acc (Judge) | Token-Overlap FP | Any-Credit FP |
|---|---|---|---|---|---|---|
| Uncompressed | 1555 | 0.306 | 0.145 | 37.9% | 151 (9.7%) | 195 (12.5%) |
| Baseline 70% | 1555 | 0.141 | 0.055 | 17.8% | 97 (6.2%) | 125 (8.0%) |
| **Enhanced 70%** | 1555 | 0.231 | 0.102 | **27.9%** | 158 (10.2%) | 208 (13.4%) |

The LLM-Judge semantic accuracy ranks the stores the same way Token F1 does
(Uncompressed 37.9 % > Enhanced 27.9 % > Baseline 17.8 %), confirming the Enhanced
advantage is real and not a scoring artifact. Grounding: **117/158 (74.1 %)** of
flagged token-overlap false positives are traceable to the retrieved nodes — the
rest are reader-fabricated dates, **not** hallucinated merges from the compressor.

Full reports: [`results/qwen35_4b_sft_dpo_comparison.json`](results/qwen35_4b_sft_dpo_comparison.json),
[`results/qwen35_4b_sft_dpo_benchmarks.json`](results/qwen35_4b_sft_dpo_benchmarks.json),
[`results/false_positive_audit_report.md`](results/false_positive_audit_report.md),
[`results/false_positive_audit.json`](results/false_positive_audit.json).

---

## 4. Repository layout

```
MemForest_Team_Release/
├── memforest_core.py            # official re-exports, MST selectors, hybrid retriever, AGPR, lossless safeguard
├── memforest_runtime.py         # local model runtime (embedder, 4-bit LLM, batched generation), prompts, store helpers
├── 01_prepare_data.py           # builds the Uncompressed + Baseline 70% stores
├── 03_compress_enhanced.py      # Entity-Aware MST + SFT+DPO merge + Lossless Safeguard
├── 05_benchmark_all.py          # full benchmark driver (compression / retrieval / QA phases)
├── 09_compare_compressors.py    # side-by-side compressor comparison table
├── audit/                       # LLM-Judge false-positive audit (4 steps)
├── official_repo/               # MIT-licensed official MemForest.py (parity dependency) + LICENSE
├── data/real_world_val/         # lightweight real-world validation data (QMSum, MSC)
├── results/                     # final benchmark + audit reports (JSON / Markdown)
├── requirements_reader.txt      # .venv (reader) environment
└── requirements_compressor.txt  # .venv_qwen35 (compressor) environment
```

---

## 5. Setup

### 5.1 Compressor environment (`.venv_qwen35`)

```powershell
py -3.13 -m venv .venv_qwen35
.\.venv_qwen35\Scripts\python.exe -m pip install --upgrade pip
.\.venv_qwen35\Scripts\python.exe -m pip install -r requirements_compressor.txt
```

### 5.2 Reader environment (`.venv`)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements_reader.txt
```

> On Linux use `python3 -m venv .venv_qwen35` and `.venv_qwen35/bin/python`.
> Both requirements files already start with
> `--extra-index-url https://download.pytorch.org/whl/cu124`, so the CUDA 12.4
> PyTorch wheels resolve out of the box.

### 5.3 Models and datasets

Model weights are downloaded on first use and cached by Hugging Face:

- Compressor base: `unsloth/Qwen3.5-4B` (pinned revision) + `Abdulmjeedk/Qwen3.5-4B-MemForest-SFT-DPO` (`dpo` LoRA).
- Reader: `Qwen/Qwen2.5-7B-Instruct`.
- Embedder: `BAAI/bge-large-en-v1.5`.

Datasets are fetched automatically on first run:

- **LoCoMo** → `artifacts/locomo10.json` (downloaded from the snap-research repo).
- **LongMemEval / PersonaMem** → `artifacts/datasets/` (downloaded from the
  `Celina-love-sweet/MemForest_data` HF dataset).
- **Real-world validation** (QMSum, MSC) → already included under
  `data/real_world_val/`.

To stage models locally instead of downloading, place each snapshot under
`models/<repo-name>/` (e.g. `models/Qwen2.5-7B-Instruct/`); the runtime prefers a
local snapshot when `models/<name>/config.json` exists.

---

## 6. Running the pipeline

### 6.1 Build the Enhanced 70 % store (Qwen3.5-4B compressor)

```powershell
# 1. build the Uncompressed + Baseline 70% stores (reader env)
.\.venv\Scripts\python.exe 01_prepare_data.py --indices 0,1,2 --batch-size 12

# 2. compress with the Qwen3.5-4B SFT+DPO compressor (compressor env)
.\.venv_qwen35\Scripts\python.exe 03_compress_enhanced.py --compressor qwen35_4b_sft_dpo --batch-size 8
```

### 6.2 Run the full benchmark (LoCoMo + LongMemEval)

```powershell
# compression + retrieval + QA phases (compressor env for the compression phase)
.\.venv_qwen35\Scripts\python.exe 05_benchmark_all.py --tag qwen35_4b_sft_dpo `
    --compressor qwen35_4b_sft_dpo --benchmarks locomo,longmemeval `
    --locomo-limit 0 --longmemeval-limit 15 --seed 42 `
    --batch-size 8 --compress-token-budget 16384 --phases enhanced

# retrieval metrics for the new store (reader env)
.\.venv\Scripts\python.exe 05_benchmark_all.py --tag qwen35_4b_sft_dpo --seed 42 `
    --benchmarks locomo,longmemeval --locomo-limit 0 --longmemeval-limit 15 --phases retrieval

# fixed 7B reader-only QA pass
.\.venv\Scripts\python.exe 05_benchmark_all.py --tag qwen35_4b_sft_dpo --seed 42 `
    --benchmarks locomo,longmemeval --locomo-limit 0 --longmemeval-limit 15 `
    --reader-only --reader-model Qwen/Qwen2.5-7B-Instruct `
    --reader-batch-size 6 --reader-token-budget 4096 --top-k 5

# side-by-side comparison table
.\.venv\Scripts\python.exe 09_compare_compressors.py
```

Outputs land in `artifacts/` (created on first run; git-ignored).

### 6.3 LLM-Judge false-positive audit (optional)

```powershell
cd audit
..\.venv\Scripts\python.exe step1_regen_preds.py   # reconstruct Baseline/Uncompressed predictions
..\.venv\Scripts\python.exe step2_judge.py         # Qwen2.5-7B semantic grading
..\.venv\Scripts\python.exe step3_analyze.py       # categorise + grounding check
..\.venv\Scripts\python.exe step4_report.py        # write results/false_positive_audit.*
```

---

## 7. Notes

- The official clustering/pruning mathematics is imported verbatim from
  `official_repo/Mem0/evaluation/MemForest.py` (MIT License, included as
  `official_repo/LICENSE`). Only the model backend is substituted (local models
  instead of the OpenAI API).
- The compressor requires `transformers>=5` (hybrid `qwen3_5` architecture) and
  therefore runs from `.venv_qwen35`; the reader stays in `.venv` so its numbers
  remain comparable across runs.
- Peak VRAM: compressor **4.77 GB**, reader **6.44 GB** — both inside the 8 GB budget.
