# 01 — LoRA Explained

> This is the concept that makes the whole project possible. If you understand
> only one note, make it this one.

---

## What problem does LoRA solve?

Full fine-tuning means updating **every weight** in the model. For Llama-3.2-1B
that's ~1.2 **billion** numbers. To train them you also need to store an
optimizer state (~2× the weights) and gradients — easily **20+ GB of memory**.
On a laptop, that's a non-starter.

**LoRA (Low-Rank Adaptation)** asks a clever question:

> *What if we freeze the giant model and train only a tiny "patch" beside it?*

Result: you train **~0.1–1%** of the parameters (a few MB), on a Mac, in
minutes — and get most of the quality of full fine-tuning.

---

## The core idea (the only math you need)

A model layer is basically a big weight matrix `W`. Fine-tuning wants to nudge it
by some update `ΔW`:

```
new_output = (W + ΔW) · x
```

That `ΔW` is as huge as `W`. LoRA's insight: **the useful update is "low-rank"** —
it can be approximated by multiplying two skinny matrices `A` and `B`:

```
ΔW  ≈  B · A

        W is  (d × d)      →  e.g. 4096 × 4096  = 16.7M numbers
        A is  (r × d)  ┐
        B is  (d × r)  ┘   with r = 16  →  only ~131K numbers  (~0.8%)
```

Picture it:

```
        FROZEN                 TRAINABLE (tiny)
   ┌───────────────┐        ┌───┐
   │               │        │   │  B  (d × r)
 x │      W        │ x  +   │   │ ┌───────────┐
   │  (never moves)│        │   │ │  A (r × d)│ · x
   │               │        └───┘ └───────────┘
   └───────────────┘         the "patch" we actually learn
```

At inference you can either keep the patch separate (swap different adapters onto
one base model) or **merge** `B·A` back into `W` for a single standard model.
That's exactly the "Save Adapter vs Merge & Save" choice in the Export tab.

---

## The two knobs: `r` and `alpha`

| Knob | Code | What it controls | Practical effect |
|------|------|------------------|------------------|
| **rank `r`** | `LoraConfig(r=...)` | Width of `A`/`B` (capacity of the patch) | Higher = more expressive, more params, more memory |
| **alpha** | `lora_alpha=...` | Scaling of the patch: effective `= alpha/r` | Higher = update has more influence |
| **dropout** | `lora_dropout=...` | Regularization on the patch | Higher = less overfitting |

Common heuristic (baked into the UI defaults): **`alpha = 2 × r`**, e.g.
`r=16, alpha=32`. The Setup tab exposes exactly these three sliders.

---

## How this repo implements it — `backend/lora_utils.py`

Three small functions, one job each. Walk them in order:

### 1. Find *which* layers to patch

```python
def find_target_modules(base_model, exclude_names=None):
    if exclude_names is None:
        exclude_names = {"lm_head", "embed_tokens", "wte", "wpe", "ln_f"}
    found_modules = set()
    for name, module in base_model.named_modules():
        if isinstance(module, torch.nn.Linear):      # only Linear layers
            found_modules.add(name.split(".")[-1])    # keep the short name
    return list(found_modules - exclude_names)        # drop embeddings/head
```

- **What:** scans the model, collects the names of every `Linear` layer.
- **Why exclude the set?** The embedding (`embed_tokens`) and output head
  (`lm_head`) are special — patching them is usually wasteful or destabilizing.
  LoRA shines on the attention/MLP projection layers (`q_proj`, `v_proj`, …).
- **Why auto-discover** instead of hardcoding `["q_proj","v_proj"]`? Because
  different model families name their layers differently. Auto-discovery makes
  the app work across models — a genuinely nice touch.

> 🔎 Trade-off worth noting: this targets **all** discovered Linear layers. That
> maximizes quality but also parameter count/memory. Classic LoRA papers often
> patch only `q_proj`/`v_proj`. This is a design choice, not a bug — but it's a
> knob you could expose later.

### 2. Build the config

```python
def create_lora_config(r, alpha, dropout, modules_to_target):
    return LoraConfig(
        r=r, lora_alpha=alpha, target_modules=modules_to_target,
        lora_dropout=dropout, bias="none",
        task_type=TaskType.CAUSAL_LM,     # tells PEFT this is a text generator
    )
```

Pure translation of the UI sliders into a `peft.LoraConfig`. `task_type` is the
one non-obvious field: it tells PEFT how to wire the adapters for a
**causal language model** (next-token prediction), vs. classification, etc.

### 3. Wrap the model + turn on memory savers

```python
def apply_lora_to_model(model, lora_config, enable_gradient_checkpointing=True):
    peft_model = get_peft_model(model, lora_config)   # ← the magic line
    if enable_gradient_checkpointing:
        peft_model.gradient_checkpointing_enable()
    peft_model.enable_input_require_grads()
    if hasattr(peft_model, "config"):
        peft_model.config.use_cache = False
    return peft_model
```

Four lines, each earning its place:

| Line | What it does | Why |
|------|--------------|-----|
| `get_peft_model` | Freezes base weights, injects `A`/`B` adapters | The heart of LoRA |
| `gradient_checkpointing_enable` | Recompute activations instead of storing them | Trades compute for **less memory** (key on a laptop) |
| `enable_input_require_grads` | Forces gradients to flow to inputs | **Required** for grad-checkpointing to work with a frozen base |
| `use_cache = False` | Disable the KV cache during training | The cache conflicts with gradient checkpointing |

That last pair is a subtle, correct detail — many first-time implementations
forget `enable_input_require_grads()` and get silent "no gradient" errors.

---

## Where you *see* the payoff in the UI

After Apply LoRA, `tabs.py` prints:

```python
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total     = sum(p.numel() for p in model.parameters())
# "% Trainable" ≈ 0.5–1%
```

That "% Trainable" metric is LoRA's whole value proposition on screen: ~1% of the
parameters, ~99% of the quality.

---

## One-paragraph summary

LoRA freezes the big model and learns a tiny low-rank "patch" (`B·A`) beside each
Linear layer. You control its capacity with `r`, its strength with `alpha`, and
its regularization with `dropout`. This repo auto-discovers the layers to patch,
builds a `LoraConfig`, wraps the model with `get_peft_model`, and switches on
gradient checkpointing so it all fits in a Mac's memory.

## Real-world impact

LoRA is *the* reason open-source fine-tuning exploded — it turns a data-center
job into a laptop job, and lets you keep dozens of task-specific adapters
(a few MB each) around one shared base model. Being able to explain the `B·A`
decomposition and why `use_cache=False`/`enable_input_require_grads` are needed
is exactly the kind of depth that stands out in an ML engineering interview.

## Next

- **Note 02 — Model Loading & Apple MPS**: how the base model gets onto the GPU,
  and the FP16-vs-FP32 subtlety that's currently a bug in this repo.
