"""
Dataset loading endpoints.
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from lora_studio.core import prepare_dataset
from lora_studio.config import (
    DATASET_PRESETS,
    DEFAULT_TEXT_COLUMN,
    DEFAULT_NUM_SAMPLES,
    DEFAULT_MAX_LENGTH,
)
from lora_studio.api.state import app_state

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


class LoadDatasetRequest(BaseModel):
    dataset_name: str
    num_samples: int = DEFAULT_NUM_SAMPLES
    max_length: int = DEFAULT_MAX_LENGTH
    text_column: str = DEFAULT_TEXT_COLUMN


@router.get("/presets")
def list_presets():
    """Return preset dataset identifiers and defaults."""
    return {
        "presets": DATASET_PRESETS,
        "defaults": {
            "text_column": DEFAULT_TEXT_COLUMN,
            "num_samples": DEFAULT_NUM_SAMPLES,
            "max_length": DEFAULT_MAX_LENGTH,
        },
    }


@router.get("/status")
def dataset_status():
    """Current dataset state."""
    return {
        "loaded": app_state.dataset_loaded,
        "dataset_name": app_state.dataset_name,
        "train_samples": app_state.train_samples,
        "eval_samples": app_state.eval_samples,
    }


@router.post("/load")
def load_dataset(req: LoadDatasetRequest):
    """Load, shuffle, tokenize, and split a dataset."""
    if not app_state.model_loaded:
        raise HTTPException(400, "Load a model first")
    if not req.dataset_name.strip():
        raise HTTPException(400, "dataset_name is required")

    try:
        train_ds, eval_ds, total = prepare_dataset(
            req.dataset_name,
            req.num_samples,
            app_state.tokenizer,
            req.max_length,
            req.text_column,
        )
    except Exception as e:
        raise HTTPException(500, f"Failed to load dataset: {e}") from e

    app_state.train_dataset = train_ds
    app_state.eval_dataset = eval_ds
    app_state.dataset_name = req.dataset_name
    app_state.dataset_loaded = True
    app_state.train_samples = len(train_ds)
    app_state.eval_samples = len(eval_ds)

    return {
        "status": "ok",
        "dataset_name": req.dataset_name,
        "train_samples": len(train_ds),
        "eval_samples": len(eval_ds),
        "total_loaded": total,
    }
