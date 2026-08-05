# 00 — Project Overview & Map

## What is this project?

A **Streamlit web app** that lets you fine-tune a Large Language Model with
**LoRA** on an **Apple Silicon Mac**, without writing code. You drive it through
four tabs: **Setup → Training → Testing → Export**.

Think of it as a friendly control panel bolted on top of HuggingFace's training
libraries.

---

## The two-layer architecture

The single most important design decision in this repo:

```
┌────────────────────────── app.py ──────────────────────────┐
│  Wires the two layers together. Owns page config + tabs.    │
└──────────────┬───────────────────────────┬─────────────────┘
               │                            │
     ┌─────────▼─────────┐        ┌─────────▼──────────┐
     │    frontend/      │        │     backend/       │
     │  (knows Streamlit)│  uses  │  (knows ML only)   │
     │                   │ ─────► │                    │
     │  sidebar.py       │        │  model_utils.py    │
     │  tabs.py          │        │  dataset_utils.py  │
     │  config.py        │        │  lora_utils.py     │
     │                   │        │  training_utils.py │
     │                   │        │  visualization.py  │
     └───────────────────┘        └────────────────────┘
```

**Why this matters:** every function in `backend/` takes plain arguments and
returns plain objects. It never imports `streamlit`. That means the ML logic is
**testable and reusable** on its own — you could call it from a notebook, a CLI,
or a REST API without touching the UI. This is the "separation of concerns"
principle, and it's the part of this repo most worth pointing to in an interview.

> **Rule of thumb you can reuse:** UI code depends on logic code, never the
> reverse. If your business logic imports your UI framework, they're fused and
> you can't test or reuse either half.

---

## Data flow — what happens when you click

```
SETUP TAB
  [Load Model]   → backend.load_model_and_tokenizer()  ──┐
  [Load Dataset] → backend.prepare_dataset()             │  results stored in
  [Apply LoRA]   → backend.find_target_modules()         ├─► st.session_state
                   backend.create_lora_config()          │   (the shared memory
                   backend.apply_lora_to_model()        ─┘   between tabs)
TRAINING TAB
  [Start]        → backend.get_training_args()
                   backend.create_trainer()
                   trainer.train() + trainer.evaluate()
                   backend.plot_training_metrics()  → Plotly loss curves
TESTING TAB
  [Generate]     → model.generate()                 → completed text
EXPORT TAB
  [Save Adapter] → model.save_pretrained()          → ~few MB of weights
  [Merge & Save] → model.merge_and_unload()         → full-size model
```

### The glue: `st.session_state`

Streamlit **re-runs your entire script top-to-bottom on every click**. So how
does the model you loaded in Tab 1 survive until Tab 2?

Answer: `st.session_state` — a dictionary that *persists across re-runs*. The app
stores `model`, `tokenizer`, `train_dataset`, etc. there. Each tab reads what the
previous tab wrote, and **guards** itself:

```python
# tabs.py — every tab checks the previous step finished
if not st.session_state.get("lora_applied", False):
    st.warning("⚠️ Complete the setup in the Setup tab first!")
```

This "wizard with gates" pattern is what makes a stateless framework feel like a
multi-step flow. (We'll dig into the sharp edges of this in Note 05.)

---

## File-by-file cheat sheet

| File | One-line job |
|------|--------------|
| `app.py` | Entry point: page config, render sidebar + 4 tabs |
| `frontend/config.py` | Initialize `session_state` keys; (dead) CSS hook |
| `frontend/sidebar.py` | Show device (MPS/CPU) + PyTorch version |
| `frontend/tabs.py` | **All 4 tabs' UI + button logic** (the biggest file) |
| `backend/model_utils.py` | Detect MPS; load model + tokenizer |
| `backend/dataset_utils.py` | Load a HF dataset, tokenize, train/eval split |
| `backend/lora_utils.py` | Find target layers, build LoRA config, wrap model |
| `backend/training_utils.py` | Build `TrainingArguments` + `Trainer` |
| `backend/visualization.py` | Plotly train/eval loss chart |
| `notebooks/mps-lora.ipynb` | The same workflow, programmatically |
| `Makefile` | `run`, `lint`, `install`, `prepare-env` shortcuts |

---

## The HuggingFace stack underneath

This project is mostly **orchestration** — the heavy lifting is done by four
libraries. Knowing which does what is half the battle:

| Library | Role here | Analogy |
|---------|-----------|---------|
| `transformers` | Model + tokenizer + `Trainer` | The engine |
| `peft` | LoRA adapters (`get_peft_model`) | The fuel-saver mod |
| `datasets` | Load & tokenize data | The fuel supply |
| `torch` (MPS) | Runs the math on Apple GPU | The road |

---

## What to read next

- **Note 01 — LoRA Explained**: the idea that makes fine-tuning on a laptop
  possible, and exactly how `lora_utils.py` applies it.

## Real-world impact

The clean frontend/backend split is the difference between a throwaway demo and
something you can grow into a product: add a CLI, a FastAPI endpoint, or a test
suite **without rewriting the ML core**. That extensibility is what makes a
project "resume-worthy" rather than "a cool script."
