"""
Text generation endpoint.
"""

import torch
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from lora_studio.config import DEFAULT_MAX_NEW_TOKENS, DEFAULT_TEMPERATURE, DEFAULT_TOP_P
from lora_studio.api.state import app_state

router = APIRouter(prefix="/api", tags=["generate"])


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    temperature: float = DEFAULT_TEMPERATURE
    top_p: float = DEFAULT_TOP_P


class GenerateResponse(BaseModel):
    prompt: str
    generated: str
    full_text: str


@router.get("/generate/defaults")
def generation_defaults():
    """Return default generation parameters."""
    return {
        "max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
        "temperature": DEFAULT_TEMPERATURE,
        "top_p": DEFAULT_TOP_P,
        "quick_prompts": [
            "This movie was absolutely",
            "I really enjoyed",
            "The plot was",
            "The acting performance",
        ],
    }


@router.post("/generate", response_model=GenerateResponse)
def generate_text(req: GenerateRequest):
    """Generate text from the fine-tuned model."""
    if not app_state.training.completed:
        raise HTTPException(400, "Complete training first")
    if not req.prompt.strip():
        raise HTTPException(400, "prompt is required")

    try:
        app_state.model.eval()
        inputs = app_state.tokenizer(req.prompt, return_tensors="pt").to(
            app_state.device
        )
        with torch.no_grad():
            outputs = app_state.model.generate(
                **inputs,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
                do_sample=True,
                top_p=req.top_p,
                top_k=50,
                repetition_penalty=1.1,
                pad_token_id=app_state.tokenizer.eos_token_id,
            )
        full_text = app_state.tokenizer.decode(outputs[0], skip_special_tokens=True)
        generated_only = full_text[len(req.prompt) :].strip()
    except Exception as e:
        raise HTTPException(500, f"Generation failed: {e}") from e

    return GenerateResponse(
        prompt=req.prompt,
        generated=generated_only,
        full_text=full_text,
    )
