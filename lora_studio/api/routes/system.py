"""
System info endpoint — device detection, versions.
"""

import torch
from fastapi import APIRouter

from lora_studio.core import check_mps_availability
from lora_studio.api.state import app_state

router = APIRouter(prefix="/api/system", tags=["system"])


@router.get("/info")
def system_info():
    """Return device capabilities and library versions."""
    device, mps_ok, msg = check_mps_availability()

    # Persist to state so other routes can use the device
    app_state.device = device
    app_state.mps_available = mps_ok
    app_state.device_message = msg

    return {
        "device": str(device),
        "mps_available": mps_ok,
        "message": msg,
        "torch_version": torch.__version__,
        "model_loaded": app_state.model_loaded,
        "dataset_loaded": app_state.dataset_loaded,
        "lora_applied": app_state.lora_applied,
        "training_complete": app_state.training.completed,
    }
