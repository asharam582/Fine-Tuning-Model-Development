# 🔬 The Fine-Tuning Pipeline — Deep Dive (code-linked)

> How a text dataset + a frozen LLM become a fine-tuned model, traced through **this exact repo**.
> Every step links to the real file and line. Read top-to-bottom once; then use the Q&A to rehearse.

---

## The 6-stage pipeline (the spine)

```
 ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐
 │ 1. DEVICE│──▶│ 2. MODEL │──▶│ 3. DATA  │──▶│ 4. LoRA  │──▶│ 5. TRAIN │──▶│ 6. SAVE  │
 │  pick MPS│   │ + tokens │   │ tokenize │   │  inject  │   │  the loop│   │ /test/   │
 │          │   │          │   │  + split │   │ adapters │   │          │   │ merge    │
 └──────────┘   └──────────┘   └──────────┘   └──────────┘   └──────────┘   └──────────┘
   model.py       model.py       dataset.py      lora.py       training.py    export tab
```

Two layers wrap this spine:
- **`lora_studio/core/`** — pure ML logic. Knows nothing about the UI. *This is the part that matters for interviews.*
- **`lora_studio/ui/`** — Streamlit wiring that calls core functions and shows results.

That separation is itself an interview point: **"the training code has no idea it's being driven by a web app."**

---

## Stage 1 — Pick the device (MPS vs CPU)
📄 `lora_studio/core/model.py:15` → `check_mps_availability()`

```python
mps_is_available = torch.backends.mps.is_available()
dev = torch.device("mps") if mps_is_available else torch.device("cpu")
```

- **MPS** = *Metal Performance Shaders*, Apple's GPU compute backend. It's the Mac equivalent of NVIDIA's **CUDA**.
- On your M5, the 10-core GPU does the matrix math. No NVIDIA card needed.
- **The Neural Engine (16-core ANE) is NOT used here** — PyTorch training runs on the GPU (MPS), not the ANE. The ANE is for Core ML inference. *Good thing to know so you don't overclaim in an interview.*

---

## Stage 2 — Load the model + tokenizer
📄 `lora_studio/core/model.py:37` → `load_model_and_tokenizer()`

Three things happen:

1. **Tokenizer loads** — the text↔token-ID translator that must match the model exactly.
2. **Pad token fix** (`model.py:54`): Llama has no dedicated padding token, so we alias it to the *end-of-sequence* token. Without this, batching sequences of different lengths crashes.
   ```python
   if tokenizer.pad_token is None:
       tokenizer.pad_token = tokenizer.eos_token
   ```
3. **Model loads in the right precision** (`model.py:59`) — the fixed bug:
   ```python
   load_dtype = torch.float16 if target_device.type == "cuda" else torch.float32
   ```
   | Device | dtype | Why |
   |--------|-------|-----|
   | CUDA (NVIDIA) | float16 | Half precision is fast & stable there |
   | **MPS (your Mac)** | **float32** | fp16 kernels are buggy on MPS → NaNs/crashes. Full precision is the safe default. |

   **Interview soundbite:** *"On Apple Silicon you train in FP32, because MPS's half-precision kernels are unstable — you trade some memory and speed for numerical stability."*

---

## Stage 3 — Load & tokenize the dataset
📄 `lora_studio/core/dataset.py:10` → `prepare_dataset()`

```
raw text rows ──tokenizer──▶ token IDs (padded/truncated to max_length) ──split──▶ 90% train / 10% eval
```

- **Load a slice** (`dataset.py:31`): `load_dataset(name, split="train[:1000]")` — only pulls N rows, so iteration is fast.
- **Fail-fast guard** (`dataset.py:34`): if the requested text column is missing, raise a clear error listing the columns that *do* exist. *A senior touch — errors that tell you how to fix them.*
- **Tokenize in batches** (`dataset.py:40`): `truncation=True, max_length=512, padding="max_length"`. Every sequence becomes exactly 512 tokens: longer ones cut, shorter ones padded.
- **Train/eval split** (`dataset.py:67`): `train_test_split(test_size=0.1, seed=42)`. The **seed makes it reproducible** — same split every run.

**Why an eval set matters:** it's the *held-out* data the model never trains on. Comparing train-loss vs eval-loss is how we detect **overfitting** (see Stage 5).

---

## Stage 4 — Inject LoRA adapters (the heart)
📄 `lora_studio/core/lora.py`

### 4a. Find where to inject — `find_target_modules()` (`lora.py:11`)
Scans every layer; keeps the **`nn.Linear`** ones; excludes embeddings and the output head:
```python
exclude = {"lm_head", "embed_tokens", "wte", "wpe", "ln_f"}
```
*Why exclude those?* The embedding and final-projection layers are huge and tied to vocabulary; adapting the **attention/MLP linear layers** gives the best behavior-change per parameter.

### 4b. Configure LoRA — `create_lora_config()` (`lora.py:38`)
```python
LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type=CAUSAL_LM)
```
| Param | Value | Meaning |
|-------|-------|---------|
| `r` (rank) | 16 | Size/capacity of each adapter. The two matrices are `d×r` and `r×d`. |
| `lora_alpha` | 32 | Scaling. Effective update = `(alpha/r)·B·A` = `(32/16)=2×`. |
| `lora_dropout` | 0.05 | Randomly zeroes 5% of adapter activations → regularization. |
| `bias` | none | Don't train bias terms — keep the footprint minimal. |
| `task_type` | CAUSAL_LM | Next-token prediction (GPT/Llama style). |

### 4c. Apply it — `apply_lora_to_model()` (`lora.py:63`)
```python
peft_model = get_peft_model(model, lora_config)   # freezes base, adds A,B
peft_model.gradient_checkpointing_enable()        # memory saver (Stage 5)
peft_model.config.use_cache = False               # required with grad checkpointing
```

### The math, visually
For a frozen weight matrix **W** (say 2048×2048 ≈ 4.2M numbers), LoRA adds:
```
output = W·x  +  (alpha/r)·(B · A)·x
             └──frozen──┘   └── B: 2048×16,  A: 16×2048 ──┘  = 65k numbers  (~64× smaller)
```
Only **A** and **B** get gradients. **W never moves.** That's why:
- trainable params drop ~100–1000×,
- the saved adapter is a few **MB** (not GB),
- you can keep many task-adapters for one base model.

**Interview soundbite:** *"LoRA freezes W and learns a low-rank correction B·A beside it. A big weight update is approximated by the product of two skinny matrices, so you train ~1% of the parameters."*

> We'll print the **real trainable %** for Llama-3.2-1B when we run — expect roughly **0.5–1%**.

---

## Stage 5 — The training loop
📄 `lora_studio/core/training.py` + `ui/tabs/training.py`

### Training arguments — `get_training_args()` (`training.py:16`)
The knobs that control learning:

| Arg | Default | What it does | Memory/quality effect |
|-----|---------|--------------|----------------------|
| `num_train_epochs` | 3 | Full passes over data | More = more learning, risk overfit |
| `per_device_train_batch_size` | 4 | Sequences per step | ↑ = more memory |
| `gradient_accumulation_steps` | 4 | Sum grads over N mini-batches before updating | **Fakes a bigger batch without the memory** |
| **effective batch** | **4×4=16** | what the optimizer actually sees | — |
| `learning_rate` | 2e-4 | Step size | Too high → diverge, too low → slow |
| `warmup_steps` | 100 | Ramp LR up slowly at first | Stabilizes early training |
| `gradient_checkpointing` | True | Recompute activations in backward instead of storing them | **~big memory save**, ~20% slower |
| `fp16/bf16` | False | Stay in FP32 | MPS stability (Stage 2) |
| `eval_strategy` | steps/50 | Measure eval loss periodically | Overfitting watch |
| `load_best_model_at_end` | True | Keep the best checkpoint, not the last | Guards against late overfit |
| `seed` | 42 | Reproducibility | Same run twice = same result |

### Gradient accumulation, visually
```
batch=4  ┌──┐ ┌──┐ ┌──┐ ┌──┐
tokens ▶ │b1│ │b2│ │b3│ │b4│   compute grads for each, ADD them up...
         └──┘ └──┘ └──┘ └──┘
                              ▼ after 4 (accum steps) → ONE optimizer update
                          effective batch = 16
```
*Why:* a batch of 16 might not fit in 16 GB, but 4 at a time does. You get the *stability* of a big batch at the *memory cost* of a small one.

### Run it — `create_trainer()` (`training.py:70`) then `trainer.train()`
- **`DataCollatorForLanguageModeling(mlm=False)`** (`training.py:93`): builds batches and creates the labels for **causal LM** — the label for each token is simply *the next token*. `mlm=False` = GPT-style next-token prediction (not BERT-style masking).
- **Live metrics** via `StreamlitProgressCallback` (`ui/callbacks.py:12`): HF's `Trainer` fires `on_log` every 10 steps; the callback pushes loss into the UI so you see the curve *as it trains*, not just at the end.

### Reading the loss (the data-driven part)
📄 post-training analysis: `ui/tabs/training.py:164`
```
gap = final_eval_loss − final_train_loss
gap < 0.1  → ✅ healthy
gap < 0.3  → ⚠️ slight overfitting
gap ≥ 0.3  → ❌ overfitting (fewer epochs / more dropout / more data)
```
- **Train loss** ↓ = the model is learning the training data.
- **Eval loss** ↓ too = it's *generalizing*. If eval loss starts rising while train keeps falling → **overfitting** (memorizing, not learning).

---

## Stage 6 — Save, test, merge
📄 `lora_studio/ui/tabs/export.py`, `testing.py`

Two export modes — know the trade-off cold:

| Mode | What's saved | Size | Editable later? | Use when |
|------|--------------|------|-----------------|----------|
| **Adapter only** | just A,B matrices + config | a few **MB** | ✅ swap/stack adapters | experimenting, many tasks per base |
| **Merged** | W' = W + B·A folded in, full model | **GB** | ❌ baked in | shipping one deployable model |

- **Testing** (`testing.py`): generate text with `temperature`/`top_p` to *feel* the behavior change vs. the base model.
- **Merge** (`export.py`): `model.merge_and_unload()` computes `W + (alpha/r)·B·A` and drops the adapter structure.

**Interview soundbite:** *"Keep adapters separate during development — they're tiny and composable. Merge only for deployment, when you want a single self-contained model and no longer need to edit the adaptation."*

---

## The whole thing in one breath (elevator version)
> "Load a pre-trained Llama in FP32 on Apple's MPS GPU. Tokenize a slice of a dataset and hold out 10% for eval. Freeze the model and inject LoRA adapters — small low-rank matrices next to each attention/MLP linear layer — so only ~1% of parameters train. Run a standard next-token-prediction loop with gradient accumulation and gradient checkpointing to fit 16 GB, watching train-vs-eval loss for overfitting. Save the few-MB adapter, test it, and optionally merge it into the base for deployment."

---

## 🎤 Interview Q&A drill

**Q: What problem does LoRA solve?**
Full fine-tuning updates all billions of weights → huge memory + a full-size checkpoint per task. LoRA freezes the base and trains tiny low-rank matrices, cutting trainable params ~100–1000× and checkpoints to a few MB.

**Q: What are `r` and `alpha`?**
`r` is the rank (capacity) of the adapter matrices; `alpha` scales their contribution — the effective update is `(alpha/r)·B·A`. Common heuristic: `alpha ≈ 2r`.

**Q: Why FP32 on Mac but FP16 on NVIDIA?**
MPS's half-precision kernels are unstable (NaNs/crashes). FP32 trades memory/speed for stability. On CUDA, FP16 is well-supported and faster.

**Q: What's gradient accumulation vs gradient checkpointing? (people confuse these)**
- *Accumulation*: sum gradients over several small batches before one optimizer step → simulate a **large batch** with **small-batch memory**.
- *Checkpointing*: don't store intermediate activations; **recompute** them during backprop → save memory, cost ~20% speed. Different axes, both memory tricks.

**Q: How do you know training worked / didn't overfit?**
Watch train loss ↓ and eval loss ↓ together. If eval loss rises while train falls, it's overfitting. This repo computes the final gap and flags it (`training.py:181`).

**Q: Adapter vs merged model?**
Adapter = few MB, composable, editable — best for dev. Merged = full-size, self-contained — best for deploy. Merging folds `B·A` into `W` and you lose the ability to detach it.

**Q: Does this use the Neural Engine?**
No. PyTorch training runs on the GPU via MPS. The ANE is for Core ML inference, not training.

**Q: Why `pad_token = eos_token`?**
Llama ships without a pad token, but batching variable-length sequences needs padding. Aliasing pad→eos is the standard fix.

**Q: Why `use_cache=False` during training?**
The KV-cache (for fast generation) is incompatible with gradient checkpointing; it's disabled for training and re-enabled for inference.
