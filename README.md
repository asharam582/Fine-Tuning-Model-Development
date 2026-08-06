# 🚀 LoRA Fine-Tuning Studio

[![CI](https://github.com/asharam582/Fine-Tuning-Model-Development/actions/workflows/ci.yml/badge.svg)](https://github.com/asharam582/Fine-Tuning-Model-Development/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)

A no-code **Streamlit studio for fine-tuning Large Language Models with
[LoRA](https://arxiv.org/abs/2106.09685)** on Apple Silicon (M-series) using the
**MPS** backend — train, test, and export adapters without leaving your browser.

> Fine-tune a 1–4B model on your Mac, save a few-MB adapter, and run it locally.
> No NVIDIA GPU required.

---

## ✨ Features

- 🎯 **Guided 4-step workflow** — Setup → Training → Testing → Export
- 📊 **Live training metrics** — watch the loss curve build in real time
- ⚙️ **Interactive LoRA config** — rank, alpha, dropout with sensible defaults
- 🧠 **Preset or custom models & datasets** — bring any HuggingFace repo
- 💾 **Flexible export** — save a lightweight adapter *or* a merged full model
- 🍎 **Apple MPS-aware** — device detection + FP32 stability handled for you

---

## 🏗️ Architecture

A strict **UI / core split**: the `core` layer holds all ML logic and never
imports Streamlit, so it is reusable from a notebook, a CLI, or tests.

```
                         app.py  (entry point)
                            │
                    lora_studio.ui
              (Streamlit: sidebar, tabs, callbacks)
                            │  calls
                    lora_studio.core
        (model · dataset · lora · training · visualization)
                            │
      HuggingFace stack: transformers · peft · datasets · trl · torch (MPS)
```

| Layer | Package | Responsibility |
|-------|---------|----------------|
| UI | `lora_studio/ui/` | Streamlit widgets, session state, live callbacks |
| Core | `lora_studio/core/` | Model loading, tokenization, LoRA, training, plots |
| Config | `lora_studio/config.py` | Presets and default hyperparameters, centralized |

---

## 📁 Project structure

```
.
├── app.py                       # Streamlit entry point
├── lora_studio/
│   ├── config.py                # presets & default hyperparameters
│   ├── core/                    # UI-agnostic ML logic
│   │   ├── model.py             # device detection + model/tokenizer loading
│   │   ├── dataset.py           # load + tokenize + train/eval split
│   │   ├── lora.py              # target-module discovery, LoRA config/apply
│   │   ├── training.py          # TrainingArguments + Trainer factory
│   │   └── visualization.py     # Plotly loss curves
│   └── ui/                      # Streamlit layer
│       ├── state.py             # session-state init
│       ├── sidebar.py           # device/system info
│       ├── callbacks.py         # live-metrics TrainerCallback
│       └── tabs/                # one module per workflow step
│           ├── setup.py
│           ├── training.py
│           ├── testing.py
│           └── export.py
├── notebooks/mps-lora.ipynb     # programmatic workflow
├── pyproject.toml               # package metadata + dependencies
└── docs/learning-notes/         # deep-dive notes on the design & roadmap
```

---

## 🚀 Quickstart

**Requirements:** macOS 13+ · Python 3.10+ · Apple Silicon (M1 or newer) with MPS.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt  # or: pip install -e ".[dev]"

# 3. Launch the app
streamlit run app.py             # or: make run
```

Gated models (e.g. Llama) need a HuggingFace login first:

```bash
huggingface-cli login
```

### Using the app
1. **Setup** — pick a model + dataset, then apply LoRA
2. **Training** — set hyperparameters and watch metrics stream live
3. **Testing** — generate text from your fine-tuned model
4. **Export** — save the adapter (~few MB) or a merged full model

---

## 🔧 Configuration

Presets and defaults live in one place — [`lora_studio/config.py`](lora_studio/config.py).
Add a model or dataset preset, or change a default hyperparameter, with a
single-line edit there.

---

## 🧪 Development

```bash
make lint          # pylint gate (fails under 9.0)
make prepare-env   # set up .env + install git hooks
```

- **CI:** every push/PR runs `pylint` via [GitHub Actions](.github/workflows/ci.yml).
- **Pre-push hook:** runs the lint gate locally before each push.

---

## 🍎 Apple MPS tips

- Training uses **FP32** on MPS for stability (FP16 kernels can be flaky).
- On OOM: set batch size to 1, raise gradient accumulation, lower max length,
  and use a lighter LoRA (`r=8`, `alpha=16`).
- The first epoch is slower (kernel compilation); later epochs speed up.

---

## 🗺️ Roadmap

Tracked in [`docs/learning-notes/08-improvements-roadmap.md`](docs/learning-notes/08-improvements-roadmap.md):

- [ ] Pluggable **MLX backend** alongside HuggingFace (native, faster on Apple Silicon)
- [ ] Experiment tracking + run comparison
- [ ] Unit tests for the `core` layer
- [ ] Refreshed model presets (Qwen3, Gemma 3)

---

## 📄 License

[MIT](LICENSE) © Asharam Khatik

## 🙏 Acknowledgments

Built on [Transformers](https://github.com/huggingface/transformers),
[PEFT](https://github.com/huggingface/peft),
[Datasets](https://github.com/huggingface/datasets),
[TRL](https://github.com/huggingface/trl), and
[Streamlit](https://streamlit.io/).
