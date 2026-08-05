# Learning Notes — LoRA Fine-Tuning Studio

Notes for understanding, then modernizing, this project. Read in order.
Each note is a 5–10 minute read and follows the same shape:
**What → Why → How (in this repo) → Real-world impact.**

| # | Note | What you'll learn | Status |
|---|------|-------------------|--------|
| 00 | [Project Overview & Map](00-overview.md) | What the app is, architecture, data flow | ✅ |
| 01 | [LoRA Explained](01-lora-explained.md) | The core idea + how `lora_utils.py` implements it | ✅ |
| 02 | Model Loading & Apple MPS | `model_utils.py`, dtype, device | ⏳ planned |
| 03 | Datasets & Tokenization | `dataset_utils.py`, why we pad/truncate | ⏳ planned |
| 04 | The Training Stack | `TrainingArguments`, `Trainer`, collator | ⏳ planned |
| 05 | Streamlit State & UI Flow | `session_state`, the 4-tab wizard | ⏳ planned |
| 06 | [Future-Proofing: Chips, Libraries, Models](06-hardware-and-models.md) | M4/M5 & MPS, MLX, `bitsandbytes` wart, Qwen3/Gemma3/Llama | ✅ |
| 07 | [What Should You Fine-Tune?](07-finetuning-usecases.md) | Interview framework + 6 defensible problems | ✅ |
| 08 | [Improvements & Feature Roadmap](08-improvements-roadmap.md) | Ranked fixes + the standout MLX-backend feature | ✅ |

> **Read tomorrow, in this order:** 06 → 07 → 08. They're written to answer the
> three questions you raised: new-chip/library/model currency (06), which
> fine-tuning problems to defend in an interview (07), and what to build (08).
> Notes 02–05 (the remaining code walkthroughs) are still planned.

## The mental model in one line

> A no-code web wizard that clicks together the HuggingFace training stack
> (`transformers` + `peft` + `datasets`) to fine-tune an LLM on your Mac's GPU.
