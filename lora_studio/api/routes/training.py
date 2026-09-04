"""
Training endpoints — start training in a background thread and stream live
metrics over a WebSocket.
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel
from transformers import TrainerCallback

from lora_studio.core import get_training_args, create_trainer
from lora_studio.config import (
    DEFAULT_NUM_EPOCHS,
    DEFAULT_BATCH_SIZE,
    DEFAULT_GRAD_ACCUM,
    DEFAULT_LEARNING_RATE,
)
from lora_studio.api.state import app_state

router = APIRouter(prefix="/api/training", tags=["training"])

# Connected WebSocket clients — we broadcast training logs to all of them.
_ws_clients: List[WebSocket] = []
_ws_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class StartTrainingRequest(BaseModel):
    output_name: str
    num_epochs: int = DEFAULT_NUM_EPOCHS
    batch_size: int = DEFAULT_BATCH_SIZE
    gradient_accumulation: int = DEFAULT_GRAD_ACCUM
    learning_rate: float = DEFAULT_LEARNING_RATE


# ---------------------------------------------------------------------------
# Trainer callback that pushes to app_state + WebSocket broadcast
# ---------------------------------------------------------------------------

class APIProgressCallback(TrainerCallback):
    """
    HuggingFace TrainerCallback that writes metrics to AppState and
    enqueues them for WebSocket broadcast.
    """

    def __init__(self, loop: Optional[asyncio.AbstractEventLoop] = None) -> None:
        self._loop = loop
        self._queue: List[Dict[str, Any]] = []

    def on_log(self, args, state, control, logs=None, **kwargs) -> None:
        logs = logs or {}
        step = state.global_step
        max_steps = state.max_steps

        # Update shared state (thread-safe)
        updates: Dict[str, Any] = {
            "current_step": step,
            "max_steps": max_steps,
            "latest_log": dict(logs),
        }
        if "loss" in logs:
            losses = list(app_state.training.losses)
            losses.append(logs["loss"])
            updates["losses"] = losses
        if "eval_loss" in logs:
            eval_losses = list(app_state.training.eval_losses)
            eval_losses.append(logs["eval_loss"])
            updates["eval_losses"] = eval_losses

        app_state.update_training(**updates)

        # Schedule WebSocket broadcast on the event loop
        msg = {
            "type": "log",
            "step": step,
            "max_steps": max_steps,
            "progress": round(step / max_steps, 4) if max_steps else 0,
            **logs,
        }
        if self._loop and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(
                asyncio.ensure_future,
                _broadcast(msg),
            )


async def _broadcast(msg: dict) -> None:
    """Send a JSON message to every connected WebSocket client."""
    with _ws_lock:
        clients = list(_ws_clients)
    dead: List[WebSocket] = []
    for ws in clients:
        try:
            await ws.send_json(msg)
        except Exception:
            dead.append(ws)
    if dead:
        with _ws_lock:
            for ws in dead:
                if ws in _ws_clients:
                    _ws_clients.remove(ws)


# ---------------------------------------------------------------------------
# Training thread
# ---------------------------------------------------------------------------

def _run_training_thread(req: StartTrainingRequest, loop: asyncio.AbstractEventLoop) -> None:
    """Execute training in a background thread so the server stays responsive."""
    try:
        training_args = get_training_args(
            output_dir=f"./{req.output_name}-finetuned",
            num_epochs=req.num_epochs,
            batch_size=req.batch_size,
            gradient_accumulation_steps=req.gradient_accumulation,
            learning_rate=req.learning_rate,
        )

        callback = APIProgressCallback(loop=loop)

        trainer = create_trainer(
            model=app_state.model,
            tokenizer=app_state.tokenizer,
            train_dataset=app_state.train_dataset,
            eval_dataset=app_state.eval_dataset,
            training_args=training_args,
            callbacks=[callback],
        )
        app_state.trainer = trainer
        app_state.output_name = req.output_name

        result = trainer.train()

        # Final eval
        eval_results = trainer.evaluate()

        app_state.log_history = list(trainer.state.log_history)

        app_state.update_training(
            is_running=False,
            completed=True,
            train_loss=result.training_loss,
            eval_loss=eval_results.get("eval_loss"),
            runtime_seconds=result.metrics.get("train_runtime"),
            total_steps=result.global_step,
        )

        # Broadcast completion
        if loop and not loop.is_closed():
            loop.call_soon_threadsafe(
                asyncio.ensure_future,
                _broadcast({
                    "type": "complete",
                    "train_loss": result.training_loss,
                    "eval_loss": eval_results.get("eval_loss"),
                    "runtime_seconds": result.metrics.get("train_runtime"),
                    "total_steps": result.global_step,
                }),
            )

    except Exception as e:
        app_state.update_training(is_running=False, error=str(e))
        if loop and not loop.is_closed():
            loop.call_soon_threadsafe(
                asyncio.ensure_future,
                _broadcast({"type": "error", "message": str(e)}),
            )


# ---------------------------------------------------------------------------
# REST endpoints
# ---------------------------------------------------------------------------

@router.get("/status")
def training_status():
    """Current training progress snapshot."""
    return app_state.read_training()


@router.get("/defaults")
def training_defaults():
    """Return default training hyperparameters."""
    return {
        "num_epochs": DEFAULT_NUM_EPOCHS,
        "batch_size": DEFAULT_BATCH_SIZE,
        "gradient_accumulation": DEFAULT_GRAD_ACCUM,
        "learning_rate": DEFAULT_LEARNING_RATE,
    }


@router.post("/start")
def start_training(req: StartTrainingRequest):
    """Kick off training in a background thread."""
    if not app_state.lora_applied:
        raise HTTPException(400, "Apply LoRA first")
    if not app_state.dataset_loaded:
        raise HTTPException(400, "Load a dataset first")
    if app_state.training.is_running:
        raise HTTPException(409, "Training already in progress")
    if not req.output_name.strip():
        raise HTTPException(400, "output_name is required")

    # Reset progress
    app_state.training.reset()
    app_state.update_training(is_running=True)

    # Get the running event loop so the callback can broadcast
    loop = asyncio.get_event_loop()

    thread = threading.Thread(
        target=_run_training_thread,
        args=(req, loop),
        daemon=True,
    )
    thread.start()

    return {
        "status": "started",
        "output_name": req.output_name,
        "effective_batch_size": req.batch_size * req.gradient_accumulation,
    }


@router.get("/history")
def training_history():
    """Return the full trainer log history (available after training)."""
    return {"history": app_state.log_history}


# ---------------------------------------------------------------------------
# WebSocket endpoint — live metrics stream
# ---------------------------------------------------------------------------

@router.websocket("/ws")
async def training_ws(ws: WebSocket):
    """
    Live training metrics stream.

    The client connects here before starting training. Every time the
    TrainerCallback fires on_log, we push a JSON message with step,
    progress fraction, loss, and eval_loss.
    """
    await ws.accept()
    with _ws_lock:
        _ws_clients.append(ws)
    try:
        while True:
            # Keep the connection alive; the client can send pings
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        with _ws_lock:
            if ws in _ws_clients:
                _ws_clients.remove(ws)
