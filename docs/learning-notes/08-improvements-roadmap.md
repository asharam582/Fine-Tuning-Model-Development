# 08 — Improvements & Feature Roadmap

> How to turn this from "nice demo" into a project worth putting on a resume.
> Ordered by **impact ÷ effort**. Each item: what, why, and how hard.

---

## Tier 1 — Fix what's broken (do these first; they're credibility)

These are correctness bugs. Shipping them fixed shows you can *read* code, not
just add to it.

| # | Fix | Why it matters | Effort |
|---|-----|----------------|--------|
| 1 | **Live training metrics** via a `TrainerCallback` | Right now the progress bar jumps 0→100 *after* training. The headline feature ("real-time monitoring") is fake. | M |
| 2 | **FP16 → FP32 on load** | `model_utils.py` loads `float16`, but README + training config demand FP32 for MPS stability. Self-contradiction → instability. | S |
| 3 | **Configurable dataset text column** | `dataset_utils.py` hardcodes `examples["text"]`; custom datasets crash. Also fix the invalid preset names (`wikitext-2-raw-v1`, `tiny_shakespeare` aren't loadable as-is). | S |
| 4 | **Drop or replace `bitsandbytes`** | It's CUDA-only — dead weight on this Mac-targeted repo (see Note 06). | S |
| 5 | **Narrow the `except Exception`** in export tab | Swallows real errors; makes debugging painful. | S |

> **S** = <1 hr, **M** = a few hrs, **L** = a day+.

---

## Tier 2 — Make it a real engineering project

| Feature | What it adds | Why it's resume-gold |
|---------|--------------|----------------------|
| **Test suite + CI** | `pytest` on the `backend/` functions + GitHub Actions | The Makefile & pre-push hook already *reference* tests that don't exist. Adding them turns a dormant promise into proof you write testable code. |
| **Experiment tracking** | Log each run's hyperparams + metrics to JSON (or TensorBoard/W&B) | Currently `report_to="none"` — runs vanish. A "compare runs" view shows ML maturity. |
| **Config persistence** | Save/load a run config (YAML) | Reproducibility — the thing every ML reviewer looks for. |
| **Background training** | Run `trainer.train()` off the UI thread | Fixes the frozen-UI problem structurally; pairs with Tier-1 #1. |
| **Dataset preview + validation** | Show a few tokenized samples before training | Catches the "wrong column" class of bugs early. |

---

## Tier 3 — The standout feature (pick ONE to go deep)

One deep feature beats five shallow ones on a resume. Strongest candidate:

### 🌟 Pluggable training backend: HuggingFace **+ MLX**

```
        ┌── UI (unchanged) ──┐
        │                    │
   ┌────▼─────┐       select backend
   │ Trainer  │◄──────────────┐
   │ interface│               │
   └────┬─────┘         ┌──────┴───────┐
        │               │              │
  ┌─────▼─────┐   ┌─────▼─────┐  ┌─────▼─────┐
  │ HF/PEFT   │   │ MLX/mlx-lm│  │ (future)  │
  │ backend   │   │ backend   │  │ CUDA      │
  └───────────┘   └───────────┘  └───────────┘
```

- **What:** define a small `TrainerBackend` interface (`load / apply_lora /
  train / generate / export`), implement it twice — the existing HF path and a
  new **MLX** path.
- **Why it's impressive:** it's a real application of the **Strategy pattern** +
  **dependency inversion**, it makes the project *measurably faster* (MLX is much
  quicker on Apple Silicon — Note 06), and it gives you a benchmark story
  ("MLX vs PyTorch-MPS on the same M-chip").
- **Bonus:** unlocks first-class **QLoRA** (4-bit) via MLX, which the current
  stack can't do on Mac.

### Runner-up ideas (if MLX is too big a lift)
- **Adapter hub:** manage multiple saved LoRA adapters, hot-swap them onto one
  base model (shows you understand LoRA's real superpower).
- **Eval harness:** beyond loss — task-specific metrics (JSON-valid %, accuracy)
  tied to the use-case you pick in Note 07.
- **One-click export to Ollama / GGUF** for local serving.

---

## Suggested order for tomorrow's decision

```
Week 1  →  Tier 1 fixes  (correctness; small, high-trust wins)
Week 2  →  Tests + CI + experiment tracking  (engineering credibility)
Week 3+ →  ONE Tier-3 feature, gone deep  (the thing you talk about)
           + refresh model presets to Qwen3/Gemma3/Llama-3.1 (Note 06)
           + build ONE real fine-tune use-case (Note 07)
```

## The resume line this builds toward

> *"Built a no-code LoRA fine-tuning studio for Apple Silicon with a pluggable
> HuggingFace/MLX backend, live training metrics, experiment tracking, and a test
> suite — and used it to fine-tune Qwen3-4B for [structured extraction], cutting
> schema errors from 20% to 1%."*

Every clause in that sentence maps to an item above. That's the target.

## One-paragraph summary

Fix the five correctness bugs first (they're cheap and build trust), add
tests/CI + experiment tracking to prove engineering maturity, then go **deep on
one** standout feature — the HuggingFace-plus-MLX pluggable backend is the
highest-impact choice because it's a clean design pattern, a real speedup, and a
great interview story.
