"""
End-to-end LoRA fine-tuning runner (CLI).

Runs the whole 6-stage pipeline by REUSING ``lora_studio.core`` (never
reimplementing it): load -> baseline generation -> tokenize -> apply LoRA ->
train -> evaluate -> after generation -> save adapter -> persist metrics.

Outputs land in ``runs/<output>/``:
    - metrics.json   full config, trainable %, loss history, overfit verdict
    - loss.png       train/eval loss curve (matplotlib)
    - adapter/       the LoRA adapter (a few MB) + tokenizer

A compact summary block is also appended to ``LEARNING_LOG.md``.

Implements the contract in ``docs/NEXT_STAGE_SPEC.md`` including its critical
sections (step-schedule math, generation cache handling, matplotlib plotting,
gated-model guard, MPS fallback).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

# C7: allow ops without an MPS kernel to fall back to CPU instead of crashing.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
# Silence the tokenizers fork warning in a multi-process DataLoader context.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# These imports MUST follow the env-var setup and the matplotlib backend choice,
# so the "import at top" lint rule is intentionally disabled for this block.
# pylint: disable=wrong-import-position
import matplotlib

matplotlib.use("Agg")  # headless: render to file, never open a window
import matplotlib.pyplot as plt  # noqa: E402  (after backend selection)
import torch  # noqa: E402
from transformers import set_seed  # noqa: E402

from lora_studio.core import (  # noqa: E402
    apply_lora_to_model,
    check_mps_availability,
    create_lora_config,
    create_trainer,
    find_target_modules,
    get_training_args,
    load_model_and_tokenizer,
    prepare_dataset,
)
from lora_studio.config import (  # noqa: E402
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TEXT_COLUMN,
    DEFAULT_TOP_P,
)

# Fixed prompts used for BOTH baseline (pre-LoRA) and after (post-train)
# generation, so the comparison is apples-to-apples.
EVAL_PROMPTS: List[str] = [
    "This movie was absolutely",
    "The plot was",
    "I really enjoyed",
]

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEARNING_LOG = os.path.join(REPO_ROOT, "LEARNING_LOG.md")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    """Parse command-line arguments (see docs/NEXT_STAGE_SPEC.md section 2)."""
    parser = argparse.ArgumentParser(
        description="Run an end-to-end LoRA fine-tune on Apple Silicon (MPS).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        default="meta-llama/Llama-3.2-1B-Instruct",
        help="HuggingFace base model id.",
    )
    parser.add_argument(
        "--dataset",
        default="stanfordnlp/imdb",
        help="HuggingFace dataset id (datasets>=5 needs 'namespace/name').",
    )
    parser.add_argument(
        "--text-column",
        default=DEFAULT_TEXT_COLUMN,
        help="Dataset column holding the training text.",
    )
    parser.add_argument(
        "--output",
        default="llama1b-imdb-lora",
        help="Run name; artifacts go to ./runs/<output>/.",
    )
    parser.add_argument("--samples", type=int, default=500, help="Rows to load.")
    parser.add_argument(
        "--max-length", type=int, default=256, help="Token sequence length."
    )
    parser.add_argument("--epochs", type=int, default=1, help="Training epochs.")
    parser.add_argument(
        "--batch-size", type=int, default=1, help="Per-device batch size."
    )
    parser.add_argument(
        "--grad-accum", type=int, default=8, help="Gradient accumulation steps."
    )
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate.")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank.")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA alpha.")
    parser.add_argument(
        "--lora-dropout", type=float, default=0.05, help="LoRA dropout."
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Tiny fast run to validate the pipeline (overrides sizing args).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")

    args = parser.parse_args()

    if args.smoke:
        # A run that finishes in ~1-3 min purely to prove the loop works.
        args.samples = 40
        args.max_length = 128
        args.epochs = 1
        args.batch_size = 1
        args.grad_accum = 1

    return args


def banner(title: str) -> None:
    """Print a section banner."""
    print("\n" + "=" * 60 + f"\n> {title}\n" + "=" * 60)


def print_config(args: argparse.Namespace) -> None:
    """Echo the resolved configuration as an aligned table."""
    banner("PHASE 0: Setup & resolved config")
    for key, value in vars(args).items():
        print(f"  {key:<14}: {value}")


# ---------------------------------------------------------------------------
# Generation helper (used for baseline AND after) -- C2, C3
# ---------------------------------------------------------------------------
def generate_text(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    model: Any,
    tokenizer: Any,
    device: torch.device,
    prompt: str,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float = DEFAULT_TOP_P,
) -> str:
    """
    Generate a completion for ``prompt`` and return the full decoded text.

    Handles the LoRA-specific gotcha: the PEFT path sets ``use_cache=False``,
    which makes generation slow/incorrect, so we flip it on for inference and
    restore it afterwards (C2). We also pass ``pad_token_id`` explicitly since
    Llama has no dedicated pad token (C3).
    """
    prev_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = True
    model.eval()

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            top_k=50,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id,
        )

    model.config.use_cache = prev_cache
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


# ---------------------------------------------------------------------------
# Model loading with a friendly gated-repo guard -- C8
# ---------------------------------------------------------------------------
def load_model_guarded(model_id: str, device: torch.device):
    """Load model+tokenizer, turning access/lookup errors into human messages."""
    try:
        return load_model_and_tokenizer(model_id, device)
    except Exception as exc:  # noqa: BLE001 - re-raised below with guidance
        name = type(exc).__name__
        if "Gated" in name:
            print(
                f"\nAccess to '{model_id}' is gated and not yet approved for your "
                "account.\nRequest it on the model's HuggingFace page, then run "
                "`.venv/bin/hf auth login`."
            )
            sys.exit(1)
        if isinstance(exc, OSError) or "Validation" in name or "Repository" in name:
            print(
                f"\nCould not load '{model_id}'. Check the id is correct and that "
                "you are logged in (`.venv/bin/hf auth login`).\nDetails: "
                f"{exc}"
            )
            sys.exit(1)
        raise


# ---------------------------------------------------------------------------
# Step schedule -- C4, C5 (the #1 place naive code breaks)
# ---------------------------------------------------------------------------
def compute_schedule(
    n_train: int, batch_size: int, grad_accum: int, epochs: int
) -> Dict[str, int]:
    """
    Derive logging/eval/save/warmup steps from the real optimizer-step count.

    ``get_training_args`` sets ``load_best_model_at_end=True``, so HuggingFace
    requires (1) eval to happen at least once (eval_steps <= max_steps) and
    (2) save_steps to be an integer multiple of eval_steps. We satisfy both by
    setting save_steps == eval_steps. Warmup is ~10% of the run, never the
    default 100 which would swallow a short run and leave the loss flat (C5).
    """
    steps_per_epoch = math.ceil(n_train / (batch_size * grad_accum))
    max_steps = max(1, steps_per_epoch * epochs)

    eval_steps = max(1, max_steps // 5)
    save_steps = eval_steps  # multiple of eval_steps -> constraint satisfied
    logging_steps = max(1, eval_steps // 2)
    warmup_steps = max(1, int(0.1 * max_steps))

    return {
        "max_steps": max_steps,
        "eval_steps": eval_steps,
        "save_steps": save_steps,
        "logging_steps": logging_steps,
        "warmup_steps": warmup_steps,
    }


# ---------------------------------------------------------------------------
# Metrics extraction & persistence
# ---------------------------------------------------------------------------
def _loss_series(history: List[Dict[str, Any]], key: str) -> List[Dict[str, float]]:
    """Pull (step, value) pairs for a loss key out of the trainer log history."""
    return [
        {"step": entry.get("step", i), "value": entry[key]}
        for i, entry in enumerate(history)
        if key in entry
    ]


def verdict_for_gap(gap: Optional[float]) -> str:
    """Overfitting verdict; thresholds mirror ui/tabs/training.py."""
    if gap is None:
        return "unknown (no train/eval loss captured)"
    if gap < 0.1:
        return "healthy - no significant overfitting"
    if gap < 0.3:
        return "slight overfitting - acceptable"
    return "overfitting - reduce epochs or raise dropout"


def dir_size_mb(path: str) -> float:
    """Total size (MB) of files directly under ``path``."""
    return sum(
        os.path.getsize(os.path.join(path, f))
        for f in os.listdir(path)
        if os.path.isfile(os.path.join(path, f))
    ) / (1024 * 1024)


def save_loss_plot(
    train_series: List[Dict[str, float]],
    eval_series: List[Dict[str, float]],
    path: str,
    title: str,
) -> None:
    """Render the loss curve with matplotlib (C6: not plotly/kaleido)."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if train_series:
        ax.plot(
            [p["step"] for p in train_series],
            [p["value"] for p in train_series],
            label="train loss",
            color="#2f6fb0",
            linewidth=2,
        )
    if eval_series:
        ax.plot(
            [p["step"] for p in eval_series],
            [p["value"] for p in eval_series],
            label="eval loss",
            color="#c9781a",
            linewidth=2,
            marker="o",
        )
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def append_learning_log(output: str, metrics: Dict[str, Any]) -> None:
    """Append a compact run summary to LEARNING_LOG.md (C9: append only)."""
    date = metrics["timestamp"][:10]
    block = (
        f"\n### Run: {output} ({date})\n\n"
        f"| Metric | Value |\n|---|---|\n"
        f"| Model | `{metrics['args']['model']}` |\n"
        f"| Dataset | {metrics['args']['dataset']} "
        f"({metrics['args']['samples']} samples) |\n"
        f"| Trainable params | {metrics['trainable_params']:,} "
        f"({metrics['trainable_pct']:.3f}%) |\n"
        f"| Final train loss | {metrics['final_train_loss']} |\n"
        f"| Final eval loss | {metrics['final_eval_loss']} |\n"
        f"| Gap | {metrics['gap']} |\n"
        f"| Verdict | {metrics['verdict']} |\n"
        f"| Runtime (s) | {metrics['train_runtime_s']} |\n"
    )
    with open(LEARNING_LOG, "a", encoding="utf-8") as handle:
        handle.write(block)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:  # pylint: disable=too-many-locals,too-many-statements
    """Run the full fine-tuning pipeline end to end."""
    args = parse_args()
    set_seed(args.seed)  # C1-adjacent: reproducibility before anything random
    print_config(args)

    device, _mps_ok, msg = check_mps_availability()
    print(msg)

    run_dir = os.path.join(REPO_ROOT, "runs", args.output)
    os.makedirs(run_dir, exist_ok=True)

    # -- Phase 1: load model ------------------------------------------------
    banner("PHASE 1: Load model & tokenizer")
    t_load = time.time()
    model, tokenizer = load_model_guarded(args.model, device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"loaded in {time.time() - t_load:.1f}s")
    print(f"total params: {total_params:,} (~{total_params / 1e9:.2f}B)")
    print(f"dtype: {next(model.parameters()).dtype} | device: {device}")

    # -- Phase 2: baseline generation (BEFORE LoRA) -- C1 -------------------
    banner("PHASE 2: Baseline generation (pre-LoRA)")
    baseline = {p: generate_text(model, tokenizer, device, p) for p in EVAL_PROMPTS}
    for prompt, text in baseline.items():
        print(f"  [{prompt}] -> {text}")

    # -- Phase 3: dataset ---------------------------------------------------
    banner("PHASE 3: Load & tokenize dataset")
    try:
        train_ds, eval_ds, _ = prepare_dataset(
            args.dataset,
            args.samples,
            tokenizer,
            args.max_length,
            args.text_column,
        )
    except KeyError as exc:
        print(f"\nDataset column problem: {exc}")
        sys.exit(1)
    print(f"train={len(train_ds)}  eval={len(eval_ds)}")

    # -- Phase 4: apply LoRA ------------------------------------------------
    banner("PHASE 4: Apply LoRA adapters")
    targets = find_target_modules(model)
    print("target modules:", targets)
    lora_config = create_lora_config(
        args.lora_r, args.lora_alpha, args.lora_dropout, targets
    )
    model = apply_lora_to_model(model, lora_config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    trainable_pct = trainable / total_params * 100
    print(f"trainable: {trainable:,} / {total_params:,} ({trainable_pct:.3f}%)")

    # -- Phase 5: schedule --------------------------------------------------
    banner("PHASE 5: Compute step schedule")
    sched = compute_schedule(
        len(train_ds), args.batch_size, args.grad_accum, args.epochs
    )
    print("  " + "  ".join(f"{k}={v}" for k, v in sched.items()))
    training_args = get_training_args(
        output_dir=os.path.join(run_dir, "checkpoints"),
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_steps=sched["warmup_steps"],
        logging_steps=sched["logging_steps"],
        eval_steps=sched["eval_steps"],
        save_steps=sched["save_steps"],
        save_total_limit=2,
    )

    # -- Phase 6: train -----------------------------------------------------
    banner("PHASE 6: Train")
    trainer = create_trainer(model, tokenizer, train_ds, eval_ds, training_args)
    try:
        train_result = trainer.train()
    except RuntimeError as exc:
        print(f"\nTraining failed (likely MPS out-of-memory): {exc}")
        print(
            "Remediation: reduce --max-length, keep --batch-size 1, raise "
            "--grad-accum, or use fewer --samples."
        )
        sys.exit(1)

    # -- Phase 7: evaluate + verdict ---------------------------------------
    banner("PHASE 7: Evaluate")
    eval_metrics = trainer.evaluate()
    history = trainer.state.log_history
    train_series = _loss_series(history, "loss")
    eval_series = _loss_series(history, "eval_loss")
    final_train = train_series[-1]["value"] if train_series else None
    final_eval = (
        eval_series[-1]["value"] if eval_series else eval_metrics.get("eval_loss")
    )
    gap = (
        final_eval - final_train
        if (final_train is not None and final_eval is not None)
        else None
    )
    verdict = verdict_for_gap(gap)
    print(f"final train={final_train}  final eval={final_eval}  gap={gap}")
    print(f"verdict: {verdict}")

    # -- Phase 8: after generation -----------------------------------------
    banner("PHASE 8: After generation (post-train)")
    after = {p: generate_text(model, tokenizer, device, p) for p in EVAL_PROMPTS}
    for prompt in EVAL_PROMPTS:
        print(f"\n  PROMPT: {prompt}")
        print(f"    before: {baseline[prompt]}")
        print(f"    after : {after[prompt]}")

    # -- Phase 9: save adapter ---------------------------------------------
    banner("PHASE 9: Save adapter")
    adapter_dir = os.path.join(run_dir, "adapter")
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    adapter_mb = dir_size_mb(adapter_dir)
    print(f"adapter saved to {adapter_dir} ({adapter_mb:.1f} MB)")

    # -- Phase 10: persist metrics -----------------------------------------
    banner("PHASE 10: Persist metrics")
    metrics: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "args": vars(args),
        "device": str(device),
        "total_params": total_params,
        "trainable_params": trainable,
        "trainable_pct": trainable_pct,
        "max_steps": sched["max_steps"],
        "final_train_loss": final_train,
        "final_eval_loss": final_eval,
        "gap": gap,
        "verdict": verdict,
        "train_runtime_s": train_result.metrics.get("train_runtime"),
        "adapter_mb": adapter_mb,
        "log_history": history,
        "generations": {
            p: {"baseline": baseline[p], "after": after[p]} for p in EVAL_PROMPTS
        },
    }
    metrics_path = os.path.join(run_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, default=str)

    plot_path = os.path.join(run_dir, "loss.png")
    save_loss_plot(train_series, eval_series, plot_path, f"Loss - {args.output}")

    append_learning_log(args.output, metrics)

    # Free unified memory (good hygiene on a 16 GB machine).
    del trainer, model
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    # -- Summary ------------------------------------------------------------
    banner("SUMMARY")
    print(f"  trainable      : {trainable:,} ({trainable_pct:.3f}%)")
    print(f"  final train    : {final_train}")
    print(f"  final eval     : {final_eval}")
    print(f"  gap / verdict  : {gap} -> {verdict}")
    print(f"  adapter size   : {adapter_mb:.1f} MB")
    print(f"  runtime (s)    : {metrics['train_runtime_s']}")
    print(f"  metrics.json   : {metrics_path}")
    print(f"  loss.png       : {plot_path}")
    print("  LEARNING_LOG.md updated.")


if __name__ == "__main__":
    main()
