# 🏗️ Next Stage — Implementation Spec: `scripts/run_finetune.py`

> **Audience:** the model/engineer who will WRITE the code (may be a smaller model than the one that
> wrote this spec). Follow it literally. Where you see **🔴 CRITICAL**, do not improvise — those are
> the exact places a naive implementation breaks. Where you see **🟡 GUIDELINE**, match the style.
>
> **Author's intent:** produce a single, dependency-safe, MPS-correct CLI that runs the whole
> fine-tune end-to-end by REUSING `lora_studio.core` (do not reinvent its functions), captures real
> metrics, and appends a data-driven entry to `LEARNING_LOG.md`.

---

## 0. Context you must not re-derive (it's already true)

- Repo is an installed package. Core ML logic lives in `lora_studio/core/` and is **UI-agnostic**
  (never imports Streamlit). You will import from it. **Do NOT touch `lora_studio/` files.**
- Env: `.venv` (Python 3.12), torch 2.13 with **MPS**, transformers 5.15, peft 0.20, datasets 5, matplotlib present.
- Device rule is already handled inside core: **FP32 on MPS/CPU, FP16 only on CUDA**. Don't override dtype.
- These core functions exist and are the ONLY ML entry points you should call
  (signatures are exact — copy them):

  ```python
  from lora_studio.core import (
      check_mps_availability,       # () -> (torch.device, bool, str)
      load_model_and_tokenizer,     # (model_id: str, device: torch.device) -> (model, tokenizer)
      prepare_dataset,              # (name, n_samples, tokenizer, max_length, text_column="text") -> (train_ds, eval_ds, n)
      find_target_modules,          # (model, exclude_names=None) -> list[str]
      create_lora_config,           # (r, alpha, dropout, target_modules) -> LoraConfig
      apply_lora_to_model,          # (model, lora_config, enable_gradient_checkpointing=True) -> PeftModel
      get_training_args,            # (output_dir, num_epochs, batch_size, grad_accum, lr, warmup_steps,
                                    #  logging_steps, eval_steps, save_steps, save_total_limit) -> TrainingArguments
      create_trainer,               # (model, tokenizer, train_ds, eval_ds, training_args, callbacks=None) -> Trainer
  )
  from lora_studio.config import (  # use these as defaults; do not hardcode duplicates
      DEFAULT_TEXT_COLUMN, DEFAULT_MAX_NEW_TOKENS, DEFAULT_TEMPERATURE, DEFAULT_TOP_P,
  )
  ```

---

## 1. What to build (deliverable)

**ONE file: `scripts/run_finetune.py`** — a CLI orchestrator. No other files. No changes to `lora_studio/`.

It runs this linear flow. Keep this order — it is load-bearing (see 🔴 CRITICAL notes):

```
 setup ─▶ load model ─▶ BASELINE gen ─▶ prepare data ─▶ apply LoRA ─▶ schedule ─▶ train
   │         (report      (BEFORE LoRA!)   (tokenize)     (report %)   (compute    (Trainer)
   │        total params)                                              steps)         │
   ▼                                                                                  ▼
 write metrics.json + loss.png + append LEARNING_LOG ◀─ save adapter ◀─ AFTER gen ◀─ evaluate
```

---

## 2. CLI contract (argparse)

```
python scripts/run_finetune.py [options]

--model        str   default "meta-llama/Llama-3.2-1B-Instruct"
--dataset      str   default "imdb"
--text-column  str   default DEFAULT_TEXT_COLUMN ("text")
--output       str   default "llama1b-imdb-lora"   (used for ./runs/<output>/ and adapter dir)
--samples      int   default 500
--max-length   int   default 256
--epochs       int   default 1
--batch-size   int   default 1
--grad-accum   int   default 8
--lr           float default 2e-4
--lora-r       int   default 16
--lora-alpha   int   default 32
--lora-dropout float default 0.05
--smoke        flag  if set, OVERRIDE to a tiny fast run (see §6) regardless of other args
--seed         int   default 42
```

🟡 **GUIDELINE:** every option needs a `help=`. Print the resolved config as a table at startup.

---

## 3. Phase-by-phase implementation

Print a clear banner before each phase: `print("\n" + "="*60 + f"\n▶ PHASE N: <name>\n" + "="*60)`.

### Phase 0 — Setup
```python
import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")   # silence fork warning
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # 🔴 CRITICAL: let unsupported ops fall back to CPU instead of crashing
from transformers import set_seed
set_seed(args.seed)                                        # 🔴 reproducibility — do this BEFORE model load
device, mps_ok, msg = check_mps_availability()
print(msg)
```

### Phase 1 — Load model + tokenizer
```python
model, tokenizer = load_model_and_tokenizer(args.model, device)
total_params = sum(p.numel() for p in model.parameters())
print(f"Total params: {total_params:,}")
```
🔴 **CRITICAL — gated-model guard.** Wrap the load in try/except and give a HUMAN message, then exit(1):
```python
from huggingface_hub.errors import GatedRepoError
# except GatedRepoError:  -> print instructions to request access + `hf auth login`, sys.exit(1)
# except OSError/HFValidationError -> "model id not found / not logged in", sys.exit(1)
```

### Phase 2 — BASELINE generation (🔴 CRITICAL: BEFORE applying LoRA)
Generate on a fixed prompt list SO WE CAN COMPARE later. This must happen while the model is still
the untouched base (cache enabled, no gradient checkpointing).
```python
EVAL_PROMPTS = [
    "This movie was absolutely",
    "The plot was",
    "I really enjoyed",
]
baseline_outputs = [generate_text(model, tokenizer, device, p) for p in EVAL_PROMPTS]
```
Implement one helper `generate_text(...)` and REUSE it for baseline and after (§3 Phase 8). Contract:
```python
def generate_text(model, tokenizer, device, prompt, max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
                  temperature=DEFAULT_TEMPERATURE, top_p=DEFAULT_TOP_P) -> str:
    prev_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = True          # 🔴 CRITICAL: LoRA path sets this False; generation needs it True (else slow/incorrect)
    model.eval()                           # 🔴 eval mode: disables dropout
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    import torch
    with torch.no_grad():                  # 🔴 no grad during inference (memory + speed)
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=True,
                             temperature=temperature, top_p=top_p, top_k=50,
                             repetition_penalty=1.1,
                             pad_token_id=tokenizer.eos_token_id)  # 🔴 avoids pad/eos warning + bad gen
    model.config.use_cache = prev_cache    # restore, so a later training phase isn't affected
    return tokenizer.decode(out[0], skip_special_tokens=True)
```

### Phase 3 — Prepare dataset
```python
train_ds, eval_ds, n = prepare_dataset(args.dataset, args.samples, tokenizer, args.max_length, args.text_column)
print(f"train={len(train_ds)}  eval={len(eval_ds)}")
```
🔴 **CRITICAL:** `prepare_dataset` raises `KeyError` if the text column is missing — catch it and print
the available columns from the message, then exit(1). Do not swallow it silently.

### Phase 4 — Apply LoRA + report trainable %
```python
targets = find_target_modules(model)
print("LoRA target modules:", targets)
cfg = create_lora_config(args.lora_r, args.lora_alpha, args.lora_dropout, targets)
model = apply_lora_to_model(model, cfg)     # returns PeftModel; sets use_cache=False, grad checkpointing ON
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
pct = trainable / total_params * 100
print(f"Trainable: {trainable:,} / {total_params:,}  ({pct:.3f}%)")   # capture this number for the log
```

### Phase 5 — Compute the step schedule (🔴 CRITICAL — this is the #1 thing naive code gets wrong)
`get_training_args` sets `load_best_model_at_end=True`. HuggingFace then imposes TWO hard constraints,
and defaults (`warmup_steps=100, eval_steps=50, save_steps=100`) VIOLATE them on small runs:

1. Evaluation and saving must actually happen at least once → `eval_steps <= max_steps`.
2. When `load_best_model_at_end=True`, **`save_steps` must be an integer multiple of `eval_steps`**.

Compute a safe schedule from the real step count:
```python
import math
steps_per_epoch = math.ceil(len(train_ds) / (args.batch_size * args.grad_accum))
max_steps = max(1, steps_per_epoch * args.epochs)

eval_steps    = max(1, max_steps // 5)      # ~5 evaluations across the run, at least every step
save_steps    = eval_steps                  # 🔴 equal ⇒ trivially a multiple of eval_steps (constraint 2 satisfied)
logging_steps = max(1, eval_steps // 2)     # log ~2× as often as we eval, for a smoother loss curve
warmup_steps  = max(1, int(0.1 * max_steps))# 🔴 10% warmup — the default 100 would swallow a whole short run
print(f"max_steps={max_steps}  eval/save={eval_steps}  log={logging_steps}  warmup={warmup_steps}")
```
Then:
```python
training_args = get_training_args(
    output_dir=f"./runs/{args.output}/checkpoints",
    num_epochs=args.epochs, batch_size=args.batch_size,
    gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr,
    warmup_steps=warmup_steps, logging_steps=logging_steps,
    eval_steps=eval_steps, save_steps=save_steps, save_total_limit=2,
)
```

### Phase 6 — Train
```python
trainer = create_trainer(model, tokenizer, train_ds, eval_ds, training_args)  # callbacks optional; Trainer logs to stdout
train_result = trainer.train()
```
🟡 **GUIDELINE:** wrap in try/except for `RuntimeError` (MPS OOM). On OOM, print a REMEDIATION message:
"reduce --max-length, set --batch-size 1, raise --grad-accum, or --samples fewer", then exit(1).

### Phase 7 — Evaluate + verdict
```python
eval_metrics = trainer.evaluate()
history = trainer.state.log_history
train_losses = [e["loss"] for e in history if "loss" in e]
eval_losses  = [e["eval_loss"] for e in history if "eval_loss" in e]
final_train = train_losses[-1] if train_losses else None
final_eval  = eval_losses[-1] if eval_losses else None
gap = (final_eval - final_train) if (final_train is not None and final_eval is not None) else None
# verdict thresholds MUST match ui/tabs/training.py: <0.1 healthy, <0.3 slight, else overfitting
```

### Phase 8 — AFTER generation (same prompts, same helper)
```python
after_outputs = [generate_text(model, tokenizer, device, p) for p in EVAL_PROMPTS]
```
Print baseline vs after side by side per prompt.

### Phase 9 — Save adapter
```python
adapter_dir = f"./runs/{args.output}/adapter"
model.save_pretrained(adapter_dir)       # LoRA only ⇒ a few MB
tokenizer.save_pretrained(adapter_dir)
```
🟡 report the directory size in MB (sum of file sizes, like `ui/tabs/export.py:_dir_size_mb`).

### Phase 10 — Persist metrics + plot + LEARNING_LOG
1. `runs/<output>/metrics.json` — a single dict with: timestamp (ISO), all resolved args, `total_params`,
   `trainable_params`, `trainable_pct`, `max_steps`, `final_train_loss`, `final_eval_loss`, `gap`,
   `verdict`, `train_runtime_s` (from `train_result.metrics["train_runtime"]`), `full log_history`,
   and `{prompt: {baseline, after}}` comparisons. Use `json.dump(..., indent=2, default=str)`.
2. `runs/<output>/loss.png` — 🔴 use **matplotlib**, NOT plotly write_image (plotly's static export
   needs `kaleido`, which is not installed → would crash). Plot train loss (by step) and eval loss on
   one figure, labelled axes, legend, title = run name. `plt.savefig(path, dpi=120, bbox_inches="tight")`.
3. Append a compact block to `LEARNING_LOG.md` (open in `"a"` mode) titled
   `### Run: <output> (<date>)` with a small markdown table of the key numbers and the verdict.
   🔴 Append only — never rewrite the file.

Finally print a one-screen SUMMARY (trainable %, final losses, gap, verdict, adapter size, runtime, paths).

---

## 4. 🔴 Critical-section checklist (verify each before you claim done)

| # | Rule | Why it breaks otherwise |
|---|------|-------------------------|
| C1 | Baseline generation happens **before** `apply_lora_to_model` | After LoRA the model behaves differently; you'd have no true "before". |
| C2 | `generate_text` sets `use_cache=True` + `model.eval()` + `torch.no_grad()`, restores cache after | LoRA sets `use_cache=False`; generating with it off is slow and can warn/mislead. Training dropout stays on without eval(). |
| C3 | `pad_token_id=tokenizer.eos_token_id` passed to `.generate()` | Llama has no pad token; without this you get warnings and degraded output. |
| C4 | Step schedule computed so `eval_steps ≤ max_steps` and `save_steps % eval_steps == 0` | `load_best_model_at_end=True` raises or never saves best otherwise. THE most common failure. |
| C5 | `warmup_steps = ~10% of max_steps`, not the default 100 | On a 45-step smoke run, 100 warmup steps = LR never ramps = loss flat = "nothing learned". |
| C6 | Loss plot uses **matplotlib**, not `plotly ... write_image` | kaleido isn't installed; plotly static export crashes. |
| C7 | `PYTORCH_ENABLE_MPS_FALLBACK=1` set before importing torch-heavy paths | Some ops lack MPS kernels; without fallback the run crashes mid-train. |
| C8 | Gated/OSError on model load caught with a human message + `sys.exit(1)` | A raw stack trace is useless to the learner; access may still be pending. |
| C9 | `LEARNING_LOG.md` opened in append mode only | Rewriting would destroy the running journal. |
| C10 | Do not modify anything under `lora_studio/` | Core is shared with the Streamlit app; changing it risks the UI. |

---

## 5. 🟡 Coding standards (match the repo — it lints at pylint ≥ 9.0)

- Module docstring at top; every function has a docstring with Args/Returns (see existing core files).
- **Type hints on every function signature.** `from __future__ import annotations` is fine.
- Catch specific exceptions (`ValueError, RuntimeError, OSError, KeyError`), never bare `except:`.
  This mirrors the existing tabs.
- `black` line length 88. Run `.venv/bin/black scripts/run_finetune.py` and
  `.venv/bin/pylint scripts/run_finetune.py --fail-under=9.0` before declaring done.
- No Streamlit imports anywhere in this script — it is a pure CLI.
- Guard entry with `if __name__ == "__main__": main()`.

---

## 6. Acceptance criteria (definition of done)

Run the **smoke test first** — it must finish in ~1–3 min on the M5 and exit 0:
```bash
.venv/bin/python scripts/run_finetune.py --smoke
```
`--smoke` overrides to: `--samples 40 --max-length 128 --epochs 1 --batch-size 1 --grad-accum 1`
(and a small model is fine, but keep the same model unless access is pending).

Done when ALL are true:
1. Smoke run exits 0 and prints baseline vs after text for each prompt.
2. `runs/<output>/` contains `metrics.json`, `loss.png`, and `adapter/` (with `adapter_model.safetensors`).
3. `metrics.json` has a non-null `trainable_pct` (~0.5–1% for Llama-1B) and a `verdict` string.
4. A new `### Run:` block is appended to `LEARNING_LOG.md`.
5. `pylint` ≥ 9.0 and `black` reports nothing to reformat.
6. No file under `lora_studio/` changed (`git status` clean there).

Only after smoke passes, run the real config (defaults) — it may take longer; that's expected.

---

## 7. Recommended configs for 16 GB M5 (memory-safe, ordered)

| Purpose | model | samples | max_len | batch | grad_accum | epochs | ~expectation |
|---------|-------|---------|---------|-------|-----------|--------|--------------|
| Smoke (verify loop) | any (or gpt2) | 40 | 128 | 1 | 1 | 1 | seconds–1 min |
| First real (Llama-1B) | Llama-3.2-1B-Instruct | 500 | 256 | 1 | 8 | 1 | ~10–25 min |
| Better result | Llama-3.2-1B-Instruct | 1000 | 384 | 2 | 8 | 2 | longer |

🔴 If OOM: drop `max_length` first, then `samples`; keep `batch=1` and raise `grad_accum` to hold the
effective batch size. FP32 1B weights alone are ~4.9 GB; activations are what blow the 16 GB budget.

---

## 8. Ready-to-paste prompt for the implementing model

> Implement `scripts/run_finetune.py` exactly as specified in `docs/NEXT_STAGE_SPEC.md`. Reuse the
> functions from `lora_studio.core` and constants from `lora_studio.config` — do not reimplement them
> and do not modify any file under `lora_studio/`. Follow every 🔴 CRITICAL item in §3–§4 precisely,
> especially the step-schedule computation (C4/C5), the `generate_text` cache handling (C2/C3), the
> matplotlib loss plot (C6), and the gated-model guard (C8). Match the repo's coding standards (§5):
> module + function docstrings, full type hints, specific exception handling, black line-length 88,
> pylint ≥ 9.0. Provide the full file. Then run the smoke test from §6 and paste the console output and
> the resulting `metrics.json`. Do not claim success until all §6 acceptance criteria pass.
