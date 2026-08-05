# 06 — Future-Proofing: New Chips, New Libraries, New Models

> Answers three questions: *Will this run on M4/M5? Are there faster libraries
> now? Which models should I actually fine-tune in 2026?*

---

## Part 1 — "Is this repo limited to M3?" → No.

**The premise is a misunderstanding, and that's good news.** The README *lists*
"M1/M2/M3" but the code depends on **MPS** (Metal Performance Shaders), which is
Apple's GPU abstraction layer. MPS is **hardware-agnostic across all Apple
Silicon** — M1 through M5, and the Ultra/Max variants.

```
Your code ──► torch.backends.mps ──► Metal ──► whatever Apple GPU is present
                                                (M1 … M4 … M5, no code change)
```

`model_utils.py` already does the right thing — it asks the OS, it doesn't
hardcode a chip:

```python
mps_is_available = torch.backends.mps.is_available()   # works on M4/M5 too
```

**So on an M4 or M5:** it just runs, and runs *faster*. Reported gains: ~19–27%
on M4 across 1.7B–30B models; M5 adds ~28% memory-bandwidth (120→153 GB/s) and
3.5–4× faster prompt processing vs M4.

✅ **Interview soundbite:** *"The app targets the MPS backend, not a specific
chip, so it's forward-compatible with every Apple Silicon generation — newer
chips just make it faster. I'd fix the README to say 'Apple Silicon (M1 or
newer)' instead of naming M3."*

---

## Part 2 — Libraries: what's changed, and the bug it exposes

### 🐛 The `bitsandbytes` problem (real finding in this repo)

`requirements.txt` lists **`bitsandbytes`**. That library is **CUDA-only** — it
does **not** run on Mac/MPS. On the repo's own target platform it's a dead,
misleading dependency. Anyone reading the requirements would assume QLoRA
(4-bit training) works here; it doesn't, out of the box.

> Fix options: (a) drop it, or (b) intentionally support quantization via a
> community fork (`mps-bitsandbytes` / `bitsandbytes-mps`) and document it. Either
> way, being able to *explain* this is a strong signal you understand the stack.

### 🚀 The big new option: Apple **MLX**

Since this repo was written, Apple's own ML framework **MLX** (+ `mlx-lm`) has
become the go-to for local training on Mac. Why it matters:

| | PyTorch + MPS (this repo) | Apple MLX (`mlx-lm`) |
|---|---|---|
| Inference speed | baseline | ~25–30× faster reported for LLMs |
| Fine-tune overhead | tensor shuffling across buses | ~30–40% lower (one flat memory space) |
| Large-tensor cap | ~4 GB single-tensor limit → OOM past ~2k tokens | no cap; uses full unified memory |
| QLoRA (4-bit) | not first-class | built in — pass a 4-bit model + `--train` |
| Ecosystem | huge (`transformers`, `peft`, `trl`) | smaller, Apple-only |
| Portability | runs on CUDA/CPU too | Apple Silicon only |

**The strategic takeaway for your resume:** you don't have to pick one. A
*compelling* upgrade to this project is a **pluggable backend**: keep the
HuggingFace path (portable, familiar) **and** add an MLX path (fast, native).
That's a genuinely impressive architecture story — see Note 08.

### Other current optimizations worth naming

- **QLoRA** — LoRA on top of a 4-bit-quantized frozen base → fit bigger models in
  less memory. First-class in MLX; CUDA-only in stock `bitsandbytes`.
- **FSDP / DeepSpeed** — multi-GPU sharding (not relevant on a single Mac, but
  good to know why it *doesn't* apply here).
- **Flash-Attention** — CUDA-oriented; MPS has its own fused kernels instead.

---

## Part 3 — Which models to fine-tune in 2026

The repo's presets (Llama-3.2-1B/3B) still work, but the interesting small-model
landscape has moved. Current strong choices in the **1B–8B** range you can run on
a Mac:

| Family | Sizes | Why pick it | License |
|--------|-------|-------------|---------|
| **Qwen3 / Qwen3.5** | 1B–4B | Best-in-class multilingual; huge fine-tune ecosystem; strong at small sizes | Apache-2.0 |
| **Gemma 3** | 4B, 12B | 4B is very RAM-efficient (~4.2 GB); **multimodal** (text+image) from 4B up | Gemma license |
| **Llama 3.1 / 3.3** | 8B | Broadest community support & tutorials; safe default | Llama license |

### How to choose (a framework, not a vibe)

```
Need images too?           → Gemma 3 4B  (multimodal)
Need many languages?       → Qwen3 4B
Need most tutorials/help?  → Llama 3.1 8B
Tightest RAM budget?       → Qwen3 1B / Gemma 3 4B
Permissive license for a
  commercial demo?         → Qwen3 / Gemma (Apache-ish) over Llama
```

**Sizing rule of thumb (LoRA, FP16, on a Mac):** rough training RAM ≈
`2 × params (GB) + overhead`. A 4B model ≈ comfortable on 16–24 GB; 7–8B wants
32 GB+. This is exactly why LoRA + a small model is the sweet spot here.

✅ **Resume upgrade:** swap the preset list to
`Qwen/Qwen3-4B`, `google/gemma-3-4b-it`, `meta-llama/Llama-3.1-8B-Instruct`.
Shows you track the field.

---

## One-paragraph summary

The repo isn't chip-locked — MPS makes it forward-compatible with M4/M5 (just
faster). The dependency list has a real wart (`bitsandbytes` is CUDA-only and
useless on Mac). The most exciting modernization is adding an **MLX backend**
alongside PyTorch, and refreshing the model presets to **Qwen3 4B / Gemma 3 4B /
Llama 3.1 8B**.

## Sources
- [MLX: The ML Framework That Made Apple Silicon Competitive (Medium, 2026)](https://medium.com/design-bootcamp/mlx-the-ml-framework-that-made-apple-silicon-competitive-c7a88d65b1d8)
- [Apple MLX in 2026: Developer Guide to Local AI on Mac](https://www.digitalapplied.com/blog/apple-mlx-framework-local-ai-developers-2026-guide)
- [Run and Fine-Tune LLMs on Mac with MLX-LM 2026 (Markaicode)](https://markaicode.com/run-fine-tune-llms-mac-mlx-lm/)
- [M5 Max vs RTX 5090: Local LLM Benchmarks 2026 (PromptQuorum)](https://www.promptquorum.com/power-local-llm/apple-mlx-vs-nvidia-cuda-local-llm-2026)
- [Best Small Language Models Under 10B Parameters in 2026 (Labellerr)](https://www.labellerr.com/blog/best-small-language-models-under-10b-parameters/)
- [Best Open-Source LLMs Updated July 2026 (AceCloud)](https://acecloud.ai/blog/best-open-source-llms/)
- [bitsandbytes Apple Silicon support issue #1460](https://github.com/bitsandbytes-foundation/bitsandbytes/issues/1460)
- [mps-bitsandbytes (community Metal fork)](https://github.com/mpsops/mps-bitsandbytes)
