"""
LoRA configuration and application endpoints.
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from lora_studio.core import find_target_modules, create_lora_config, apply_lora_to_model
from lora_studio.config import DEFAULT_LORA_R, DEFAULT_LORA_ALPHA, DEFAULT_LORA_DROPOUT
from lora_studio.api.state import app_state

router = APIRouter(prefix="/api/lora", tags=["lora"])


class ApplyLoraRequest(BaseModel):
    r: int = DEFAULT_LORA_R
    alpha: int = DEFAULT_LORA_ALPHA
    dropout: float = DEFAULT_LORA_DROPOUT


@router.get("/defaults")
def lora_defaults():
    """Return default LoRA hyperparameters."""
    return {
        "r": DEFAULT_LORA_R,
        "alpha": DEFAULT_LORA_ALPHA,
        "dropout": DEFAULT_LORA_DROPOUT,
    }


@router.get("/status")
def lora_status():
    """Current LoRA state."""
    return {
        "applied": app_state.lora_applied,
        "target_modules": app_state.target_modules,
        "trainable_params": app_state.trainable_params,
        "total_params": app_state.total_params,
        "trainable_pct": app_state.trainable_pct,
    }


@router.post("/apply")
def apply_lora(req: ApplyLoraRequest):
    """Find target modules, build a LoRA config, and inject adapters."""
    if not app_state.model_loaded:
        raise HTTPException(400, "Load a model first")

    try:
        targets = find_target_modules(app_state.model)
        config = create_lora_config(req.r, req.alpha, req.dropout, targets)
        app_state.model = apply_lora_to_model(app_state.model, config)
        app_state.lora_applied = True
        app_state.target_modules = targets

        trainable = sum(
            p.numel() for p in app_state.model.parameters() if p.requires_grad
        )
        total = sum(p.numel() for p in app_state.model.parameters())

        app_state.trainable_params = trainable
        app_state.total_params = total
        app_state.trainable_pct = round(trainable / total * 100, 3)

    except Exception as e:
        raise HTTPException(500, f"Failed to apply LoRA: {e}") from e

    return {
        "status": "ok",
        "target_modules": targets,
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": app_state.trainable_pct,
        "config": {"r": req.r, "alpha": req.alpha, "dropout": req.dropout},
    }
