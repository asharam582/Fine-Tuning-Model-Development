"""
Model loading endpoints.
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from lora_studio.core import load_model_and_tokenizer, check_mps_availability
from lora_studio.config import MODEL_PRESETS
from lora_studio.api.state import app_state

router = APIRouter(prefix="/api/models", tags=["models"])


class LoadModelRequest(BaseModel):
    model_id: str


@router.get("/presets")
def list_presets():
    """Return the list of preset model identifiers."""
    return {"presets": MODEL_PRESETS}


@router.get("/status")
def model_status():
    """Current model state."""
    return {
        "loaded": app_state.model_loaded,
        "model_id": app_state.model_id,
        "total_params": app_state.total_params,
        "lora_applied": app_state.lora_applied,
        "trainable_params": app_state.trainable_params,
        "trainable_pct": app_state.trainable_pct,
    }


@router.post("/load")
def load_model(req: LoadModelRequest):
    """Load a model and tokenizer onto the detected device."""
    if not req.model_id.strip():
        raise HTTPException(400, "model_id is required")

    # Ensure device is detected
    if app_state.device.type == "cpu" and not app_state.mps_available:
        check_mps_availability()
        device, mps_ok, msg = check_mps_availability()
        app_state.device = device
        app_state.mps_available = mps_ok

    try:
        model, tokenizer = load_model_and_tokenizer(
            req.model_id, app_state.device
        )
    except Exception as e:
        raise HTTPException(500, f"Failed to load model: {e}") from e

    app_state.model = model
    app_state.tokenizer = tokenizer
    app_state.model_id = req.model_id
    app_state.model_loaded = True
    app_state.lora_applied = False
    app_state.trainable_params = 0
    app_state.trainable_pct = 0.0

    total = sum(p.numel() for p in model.parameters())
    app_state.total_params = total

    return {
        "status": "ok",
        "model_id": req.model_id,
        "total_params": total,
        "device": str(app_state.device),
    }
