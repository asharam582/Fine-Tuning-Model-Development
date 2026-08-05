# 07 — What Should You Actually Fine-Tune? (Interview-Ready)

> The #1 interview question: *"Why did you fine-tune instead of just prompting
> the base model?"* If you can't answer that, the project looks like a toy. This
> note gives you the framework **and** six defensible problems.

---

## First: the decision framework (memorize this)

There are three tools, in increasing cost/effort. **Reach for fine-tuning only
when the cheaper two genuinely fall short.**

```
1. PROMPTING   → change the model's BEHAVIOR with instructions/examples
                 (cheapest; try first)
2. RAG         → give the model KNOWLEDGE it lacks, at query time
                 (for facts/documents; no training)
3. FINE-TUNING → bake a SKILL, FORMAT, or STYLE into the weights
                 (when behavior must be consistent, or the base can't do it)
```

The one-line rule that impresses interviewers:

> **RAG is for knowledge. Fine-tuning is for behavior.**
> If the fix is "the model needs to *know* X," use RAG. If the fix is "the model
> needs to *consistently act/speak/format* like X," fine-tune.

### When fine-tuning genuinely wins

| Signal | Why prompting/RAG isn't enough |
|--------|-------------------------------|
| Output **format** must be exact every time | Prompts drift; base model breaks schema on edge cases |
| **Style/tone/persona** must be consistent | Hard to fully specify in words; examples eat context |
| **Private vocabulary / taxonomy** the base never saw | RAG can't teach *how to reason*, only supply text |
| **Latency & cost** matter | A tuned small model replaces a huge prompt on a big model |
| **On-device / offline** requirement | Can't call a giant API; must run a small local model |
| Base model is **weak at the narrow task** | Especially true for 1–4B models — tuning closes the gap |

---

## ⚠️ Why the repo's current example is a *weak* interview story

The default dataset is **IMDB** (movie-review sentiment). That's the classic
"generic" trap: **a base Llama already does sentiment and movie-review style
perfectly from its pretraining.** If asked "why fine-tune for this?", the honest
answer is "you wouldn't" — which undercuts the whole demo.

**Use IMDB only to *prove the pipeline works*, then showcase one real problem
below.** That contrast ("I validated on IMDB, then applied it to X where tuning
was actually necessary") is itself a strong answer.

---

## Six defensible problems (pick one to actually build)

Each fits this repo's constraint: **small model + LoRA + runs on a Mac.** For
each: the task, *why the base model fails*, and the data you'd need.

### 1. Structured extraction → strict JSON
**Task:** turn messy documents (invoices, receipts, lab reports) into a fixed
JSON schema.
**Why fine-tune:** base models hallucinate fields, break the schema on unusual
inputs, and wrap answers in chatter. Tuning makes "input → *only* valid JSON in
*this* schema" reliable — the thing prompting can't guarantee.
**Data:** ~500–2k `(document, correct_json)` pairs.

### 2. Ticket/email routing into a **private taxonomy**
**Task:** classify support tickets into *your company's* 40 internal categories.
**Why fine-tune:** the base model has never seen your taxonomy or your routing
rules. RAG can hand it the category *list*, but not the *judgment* of which
borderline ticket goes where. This is behavior, not lookup.
**Data:** historical `(ticket_text, category_label)` pairs.

### 3. Brand-voice customer replies
**Task:** draft replies in one company's exact tone + policy constraints.
**Why fine-tune:** "voice" is thousands of subtle choices that don't fit in a
prompt, and it must be *consistent* across every reply. A tuned small model bakes
the voice in — cheaper and steadier than a mega-prompt on a big model.
**Data:** past approved `(customer_message, agent_reply)` pairs.

### 4. Domain jargon rewriter / summarizer
**Task:** summarize radiology reports, legal clauses, or financial filings *in
the field's own register*.
**Why fine-tune:** base models flatten domain jargon into generic prose and miss
what practitioners consider salient. Tuning teaches the *domain's* notion of
"important."
**Data:** `(long_domain_text, expert_summary)` pairs.

### 5. Natural language → a specific DSL / config
**Task:** English → valid `X`, where `X` is a narrow language: SQL for *your*
schema, a Terraform/K8s snippet, a regex, or **Pine Script** (ties directly to
your TradingView MCP project!).
**Why fine-tune:** the base knows *generic* SQL but not your tables/columns/idioms
and constraints. Tuning specializes it to *your* dialect and cuts syntax errors.
**Data:** `(instruction, correct_code)` pairs, ideally validated by running them.

### 6. On-device task specialist (distillation flavor)
**Task:** take one narrow capability a big model does well and press it into a
**1B** model for offline/edge use (e.g., a phone-sized command parser).
**Why fine-tune:** you *can't* ship the big model to the edge, and a raw 1B is too
weak. LoRA-tuning the 1B on the big model's outputs recovers most of the quality
at a fraction of the size — the exact reason small-model LoRA exists.
**Data:** prompts + a strong model's outputs as training targets.

---

## How to defend your choice in the room

Answer in this shape every time:

> 1. **The task:** "I fine-tuned a Qwen3-4B to extract fields from invoices into a
>    strict JSON schema."
> 2. **Why not prompt:** "Prompting broke the schema on ~1 in 5 unusual invoices
>    and added chatty preambles."
> 3. **Why not RAG:** "It's not a knowledge gap — the model needs to *reliably
>    produce a format*, which RAG doesn't fix."
> 4. **The evidence:** "Schema-valid outputs went from ~80% to ~99%, and I ran it
>    locally on my Mac with a few-MB LoRA adapter."

That structure — task → why-not-prompt → why-not-RAG → measured result — is what
separates "I ran a tutorial" from "I made an engineering decision."

---

## One-paragraph summary

Fine-tune for **behavior, format, style, private vocabulary, and small-model
specialization** — not for facts (that's RAG) or for things the base already
nails (like IMDB sentiment). Build one real example (structured JSON extraction
and NL→DSL are the strongest, most defensible picks), and always justify it as
task → why-not-prompt → why-not-RAG → measured result.

## Next
- **Note 08 — Improvements & Feature Roadmap**: the concrete engineering upgrades
  (live metrics, MLX backend, tests/CI, experiment tracking) that turn this into a
  showcase project.
