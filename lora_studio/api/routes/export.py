"""
Export endpoints — save the LoRA adapter or merge into the base model.
"""

import os
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional

from lora_studio.api.state import app_state

router = APIRouter(prefix="/api/export", tags=["export"])


def _dir_size_mb(path: str) -> float:
    """Total size of files directly under `path`, in megabytes."""
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            total += os.path.getsize(os.path.join(root, f))
    return total / (1024 * 1024)


class ExportRequest(BaseModel):
    output_name: Optional[str] = None


@router.post("/adapter")
def save_adapter(req: ExportRequest):
    """Save only the LoRA adapter weights (a few MB)."""
    if not app_state.training.completed:
        raise HTTPException(400, "Complete training first")

    name = req.output_name or app_state.output_name
    if not name:
        raise HTTPException(400, "output_name is required")

    path = f"./{name}-finetuned"
    try:
        app_state.model.save_pretrained(path)
        app_state.tokenizer.save_pretrained(path)
    except Exception as e:
        raise HTTPException(500, f"Save failed: {e}") from e

    size_mb = _dir_size_mb(path)

    return {
        "status": "ok",
        "path": path,
        "size_mb": round(size_mb, 1),
        "load_code": (
            f'from transformers import AutoModelForCausalLM, AutoTokenizer\n'
            f'from peft import PeftModel\n\n'
            f'base = AutoModelForCausalLM.from_pretrained("{app_state.model_id}")\n'
            f'model = PeftModel.from_pretrained(base, "{path}")\n'
            f'tokenizer = AutoTokenizer.from_pretrained("{path}")'
        ),
    }


@router.post("/merge")
def merge_and_save(req: ExportRequest):
    """Merge the LoRA adapter into the base model and save the full model."""
    if not app_state.training.completed:
        raise HTTPException(400, "Complete training first")

    name = req.output_name or app_state.output_name
    if not name:
        raise HTTPException(400, "output_name is required")

    path = f"./{name}-merged"
    try:
        merged = app_state.model.merge_and_unload()
        merged.save_pretrained(path)
        app_state.tokenizer.save_pretrained(path)
    except Exception as e:
        raise HTTPException(500, f"Merge failed: {e}") from e

    size_mb = _dir_size_mb(path)

    return {
        "status": "ok",
        "path": path,
        "size_mb": round(size_mb, 1),
        "load_code": (
            f'from transformers import AutoModelForCausalLM, AutoTokenizer\n\n'
            f'model = AutoModelForCausalLM.from_pretrained("{path}")\n'
            f'tokenizer = AutoTokenizer.from_pretrained("{path}")'
        ),
    }
