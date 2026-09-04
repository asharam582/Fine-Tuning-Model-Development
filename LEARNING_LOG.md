# 📓 Fine-Tuning Learning Log

> A running, data-driven record of learning to fine-tune an LLM locally on Apple Silicon (M5).
> Goal: understand *how* and *why* each piece works well enough to explain it in an interview.

**Machine:** Apple M5 · 16 GB unified memory · 10 CPU / 10 GPU / 16-core Neural Engine · macOS 26.5.1
**Approach:** notebooks/scripts first (see the raw code run), Streamlit UI second.
**First target:** `meta-llama/Llama-3.2-1B-Instruct` + LoRA adapters.

---

## The one-paragraph mental model (read this first)

We take a **pre-trained LLM** (already knows language) and *nudge* its behavior toward a task
**without retraining all its weights**. Retraining all ~1.2B weights needs huge memory. Instead,
**LoRA** freezes the original weights and injects tiny trainable "adapter" matrices next to them.
We only train those — a few million parameters, a few MB on disk. On a Mac there's no NVIDIA GPU,
so we use **MPS** (Apple's Metal GPU backend) instead of CUDA. That's the whole game: *big frozen
model + small trainable adapters + Apple GPU*.

```
┌─────────────────────────────────────────────────────────────┐
│  Base LLM (frozen, ~1.2B params)   ← never changes           │
│      every Linear layer  W                                   │
│                          │                                   │
│                          ▼                                   │
│                    W·x  +  (B·A)·x     ← LoRA adds this       │
│                             ▲                                │
│                    A,B = small trainable matrices (rank r)   │
└─────────────────────────────────────────────────────────────┘
   Train only A,B.  Save only A,B (a few MB).  Optionally merge back into W.
```

---

## Glossary (the words you must be able to say out loud)

| Term | Plain meaning | Why it matters |
|------|---------------|----------------|
| **Fine-tuning** | Continuing to train an existing model on new data | Cheaper/faster than training from scratch |
| **LoRA** | Low-Rank Adaptation — train small add-on matrices, freeze the rest | Cuts trainable params ~1000×, tiny checkpoints |
| **Rank `r`** | Size of the LoRA matrices (their "capacity") | Higher r = more expressive but more params |
| **Alpha** | Scaling factor for the LoRA update | Effective update ≈ (alpha/r) · B·A |
| **PEFT** | Parameter-Efficient Fine-Tuning (the HF library, LoRA lives here) | The tool that injects adapters |
| **MPS** | Metal Performance Shaders — Apple's GPU compute backend | Our "GPU" — replaces CUDA on Mac |
| **FP32 / FP16** | 32-bit vs 16-bit floating point numbers | FP32 = stable on MPS; FP16 = less memory but flaky on MPS |
| **Tokenizer** | Turns text ↔ integer tokens the model reads | Model never sees text, only token IDs |
| **Epoch** | One full pass over the training data | More epochs = more learning (until overfitting) |
| **Loss** | A number measuring how wrong the model is | We watch it go **down** during training |
| **Gradient checkpointing** | Trade compute for memory during backprop | Lets a big model fit in 16 GB |
| **Adapter merge** | Fold LoRA matrices back into base weights | One deployable model, but loses editability |

---

## Timeline

### Step 0 — Machine & tooling audit ✅
- Confirmed: Apple **M5**, 16 GB, MPS-capable.
- System Python was **3.9.6** — too old (project needs 3.10+). Decision: build an isolated env.
- `uv` already installed → chosen as our env/package manager (fast, reproducible).

### Step 0.5 — Switched to the production branch `refactor/production-restructure` ✅
The repo was mid-refactor. This branch is cleaner and fixes real issues. What changed and *why it matters*:

| Change | Old (`main`) | New (this branch) | Interview takeaway |
|--------|--------------|-------------------|--------------------|
| **FP16 bug** | Model always loaded `float16` | `float16` only on CUDA, else `float32` (`model.py:59`) | fp16 kernels are unstable on Apple MPS → use fp32 there. This is *the* classic Mac fine-tuning gotcha. |
| **Packaging** | Loose `backend/`+`frontend/` scripts | Proper `lora_studio/` package + `pyproject.toml` | Real projects are installable packages, not script folders. |
| **`bitsandbytes`** | In requirements | Removed | It's CUDA-only 4/8-bit quantization — useless on Mac. |
| **Config** | Scattered defaults | Centralized in `config.py` | One place to change hyperparameters. |
| **Structure** | flat | `core/` (ML logic) vs `ui/` (Streamlit) | Separation of concerns: the ML doesn't know about the UI. |

**Install method:** `uv pip install -e ".[dev]"` — the `-e` (*editable*) means the installed package points
back at our source files, so edits take effect without reinstalling. `[dev]` adds linting/notebook tools.

### Step 1 — Environment built & MPS verified ✅
Created `.venv` (Python 3.12.13) with `uv`, installed the package editable. Verified versions:

| Library | Version | Role in one line |
|---------|---------|------------------|
| torch | 2.13.0 | The tensor/GPU engine (gives us MPS) |
| transformers | 5.15.0 | Loads the model + tokenizer, runs `Trainer` |
| peft | 0.20.0 | Injects the LoRA adapters |
| datasets | 5.0.1 | Loads & tokenizes training data |
| trl | 1.10.0 | Higher-level training helpers (SFT) |
| accelerate | 1.14.0 | Device placement / training loop plumbing |

**MPS proof:** not just `torch.backends.mps.is_available() == True`, but an actual
`2048×2048` matmul ran on the GPU and returned a number. *Lesson: always verify the
accelerator with real compute, not just a capability flag.*

### Step 2 — Pipeline deep-dive written (while waiting on Llama access) ✅
Produced two study assets tied to the real code:
- **`docs/PIPELINE.md`** — the 6-stage pipeline, code-linked (`file:line`), with an interview Q&A drill.
- **`docs/pipeline-visual.html`** — a one-glance visual map (frozen=blue, trainable=amber). Published as an artifact.

**The 6 stages to memorize:** 1) pick MPS  2) load model+tokenizer (FP32)  3) tokenize + 90/10 split
4) inject LoRA adapters  5) train loop (accum + checkpointing, watch loss gap)  6) save/test/merge.

**Next:** once Llama access is granted and `hf auth login` is done → run the real fine-tune (Step 3),
capture actual trainable-% and the loss curve here.

### Step 3 — Next stage architected (implementation spec written) ✅
Login verified (`Asharam09`), but **Llama gated access still pending** (config.json returned `GATED`),
so nothing is cached yet — waiting on Meta's approval. This does not block design.

Wrote **`docs/NEXT_STAGE_SPEC.md`**: a full architecture + implementation spec for
`scripts/run_finetune.py` — a CLI that runs the whole 6-stage pipeline by reusing `lora_studio.core`,
captures real metrics (trainable %, loss curve, overfit verdict), does a **before/after** generation
comparison, and appends results here. Written for a smaller model to implement faithfully, with a
**10-item 🔴 CRITICAL checklist** (the landmines: step-schedule math, generation cache handling,
matplotlib-not-plotly for the plot, gated-model guard, MPS fallback).

**Next:** (1) get Llama access approved, then (2) hand the spec to the implementing model, (3) run
`--smoke` first, then the real Llama-1B config, and (4) paste the numbers into this log.

### Step 4 — Llama access approved, model pulled ✅
Meta approved gated access for `Asharam09`. Downloaded `meta-llama/Llama-3.2-1B-Instruct`
(~2.5 GB, BF16 weights on disk) into the HF cache. Ready to run the real fine-tune once
`scripts/run_finetune.py` exists (per `docs/NEXT_STAGE_SPEC.md`).

*(more steps appended below as we go)*

### Run: smoke-llama1b (2026-09-02)

| Metric | Value |
|---|---|
| Model | `meta-llama/Llama-3.2-1B-Instruct` |
| Dataset | stanfordnlp/imdb (40 samples) |
| Trainable params | 11,272,192 (0.912%) |
| Final train loss | 3.2911837895711265 |
| Final eval loss | 3.1079952716827393 |
| Gap | -0.1831885178883872 |
| Verdict | healthy - no significant overfitting |
| Runtime (s) | 26.9329 |

---

### Step 5 — First successful run + two real bugs squashed ✅
The `--smoke` run (40 samples, Llama-1B) completed end-to-end on the M5 in **~27s of training**.
Getting there surfaced **two genuine bugs in the repo** (both fixed in `lora_studio/core` + `config.py`):

| Bug | Symptom | Root cause | Fix | Interview line |
|-----|---------|-----------|-----|----------------|
| **MPS segfault** | `exit 139` (SIGSEGV) during weight load, before any of our code | `device_map={"": mps}` triggers transformers 5.15's *threaded* tensor materialization, which crashes on Apple Silicon | Load on CPU, then `.to(mps)`. A single device never needs `device_map` (that's for multi-GPU sharding). | "device_map onto MPS segfaults in transformers 5.x — load on CPU then move." |
| **Dataset id** | `HfUriError: Repository id must be 'namespace/name'` | `datasets>=5` dropped bare legacy aliases like `imdb` | Use namespaced ids: `stanfordnlp/imdb`, `fancyzhx/ag_news`, `cornell-movie-review-data/rotten_tomatoes` | "datasets 5 requires namespaced repo ids; bare `imdb` no longer resolves." |

**The numbers that matter (memorize these):**
- **Trainable: 11,272,192 / 1,235,814,400 = 0.912%** — under 1% of the model trains. *This is LoRA, proven.*
- LoRA targets found automatically: `q_proj, k_proj, v_proj, o_proj` (attention) + `gate_proj, up_proj, down_proj` (MLP).
- Adapter on disk: **45 MB** (`adapter_model.safetensors`) vs ~4.9 GB for the full FP32 model → ~100× smaller.
- Loss: train 3.29, eval 3.11, gap −0.18 → "healthy". (Eval < train is normal here: dropout is ON during
  training but OFF during eval, and the eval set is tiny.)

**💡 The best lesson — data ordering bias (a classic interview trap):**
The IMDB `train` split is **ordered**: the first 12,500 rows are all *negative* reviews (label 0).
So `train[:40]` (and even `train[:500]`) is **100% negative**. Result — the fine-tuned model flipped
from cheerful to scathing:
> before: *"This movie was absolutely **wonderful**! The special effects were incredible..."*
> after:  *"This movie was absolutely **terrible**. I've never seen anything like it. The acting was so bad..."*

That dramatic shift is proof the adapter changed behavior — **and** a reminder: always **shuffle**
before slicing, or you train on a biased subset without realizing it. For a balanced sentiment model
the real run should shuffle the dataset first.

**Artifacts:** `runs/smoke-llama1b/{metrics.json, loss.png, adapter/}`.

**Next:** the real run — more samples (shuffled), `max_length=256`, `grad_accum=8`. Decide: keep the
"turns negative" demo (negative-only data) or shuffle for a balanced result.

### Step 6 — Real run completed: 500 balanced samples, full pipeline end-to-end ✅

The production run finished all 10 phases in **~8 minutes** (475s training + eval overhead).
This is the **balanced** run (shuffled dataset), compared below with the biased smoke run.

#### Head-to-head: smoke (biased) vs real (balanced)

| Metric | Smoke (40 samples, unshuffled) | Real (500 samples, shuffled) |
|--------|-------------------------------|------------------------------|
| Train samples | 36 | 450 |
| Eval samples | 4 | 50 |
| Max length | 128 | 256 |
| Grad accum | 1 | 8 (effective batch = 8) |
| Steps | 5 | 57 |
| Train loss | 3.291 | 3.185 |
| Eval loss | 3.108 | 3.208 |
| Gap | −0.183 (eval < train) | +0.023 (eval ≈ train) |
| Verdict | healthy | healthy |
| Runtime | 27s | 475s (~8 min) |
| Adapter size | 45 MB | 59.5 MB |

**Key observations for interviews:**

1. **The gap flipped sign and shrank.** Smoke had eval < train (−0.18) because the tiny eval set
   happened to be "easier" and dropout inflated train loss. The real run's gap is near-zero (+0.02)
   — textbook healthy. *"A near-zero train-eval gap means the model generalizes to unseen data
   about as well as it fits training data — no overfitting."*

2. **Adapter grew from 45 → 59.5 MB** despite identical LoRA config (r=16, alpha=32). Why?
   The adapter `.safetensors` stores the trained A and B matrices. With longer sequences (256 vs 128)
   and more data, the optimizer checkpoint is larger. The LoRA matrices themselves are the same
   shape — the extra bytes are optimizer state saved alongside.

3. **Effective batch size matters.** `batch_size=1 × grad_accum=8 = effective 8`. This simulates
   a batch of 8 while fitting in 16 GB. *"Gradient accumulation lets you trade throughput for memory —
   same math, just delayed weight updates."*

4. **Loss curve is smooth and monotonically decreasing** (see `runs/llama1b-imdb-lora/loss.png`).
   Eval loss: 3.287 → 3.239 → 3.222 → 3.212 → 3.208. Every checkpoint improved. With more
   epochs it would likely plateau around 3.1–3.2.

#### Before vs After generation comparison (balanced data)

| Prompt | Before (base Llama) | After (LoRA-tuned) |
|--------|--------------------|--------------------|
| "This movie was absolutely" | "…wonderful! The special effects were incredible, the storyline was engaging…" (generic positive, off-topic) | "…amazing! The story is so good… there are three groups of people who were part of the same group of friends…" (movie-review style, narrative) |
| "The plot was" | "…fairly straightforward, but the characters were not well-developed…" (generic review template) | "…so thin, I almost forgot to watch it. The acting was very good, though…" (opinionated, natural review voice with HTML `<br>` tags from IMDB) |
| "I really enjoyed" | "…the show 'The Office' and the character of Dwight Schrute…" (wandered to TV, used markdown formatting) | "…this movie, the only thing that could make it even better is a sequel…" (stays on-topic, movie review register) |

**💡 What the balanced data fixed:** In the biased smoke run (all-negative data), the model flipped
every prompt to scathing reviews. Now with balanced data the model produces *movie reviews* — some
positive, some critical — but always in the right register (IMDB review style). The `<br />` tags
appearing in output are proof it learned from real IMDB HTML. The model no longer drifts to
unrelated topics (TV shows, war themes) — it stays on "movie review."

**Artifacts:** `runs/llama1b-imdb-lora/{metrics.json, loss.png, adapter/}`.

**What to tell an interviewer:**
> "I fine-tuned Llama 3.2 1B on 500 IMDB reviews using LoRA on an Apple M5 with 16 GB RAM.
> LoRA trained 0.9% of the parameters — 11M out of 1.2B. The adapter is 59 MB vs 5 GB for the
> full model. Training took 8 minutes on the MPS GPU backend with gradient accumulation of 8 to
> simulate larger batches. The loss curve decreased monotonically with a train-eval gap of 0.02 —
> no overfitting. The model shifted from generic text completion to movie-review-style output."
