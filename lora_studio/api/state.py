"""
Shared application state — the single source of truth for the loaded model,
tokenizer, datasets, and training progress.

This replaces Streamlit's `st.session_state` with a plain Python object that
any route or WebSocket handler can read/write.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch


@dataclass
class TrainingProgress:
    """Live training metrics, updated by the training callback."""

    is_running: bool = False
    current_step: int = 0
    max_steps: int = 0
    losses: List[float] = field(default_factory=list)
    eval_losses: List[float] = field(default_factory=list)
    latest_log: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    completed: bool = False
    # Final results (populated after training completes)
    train_loss: Optional[float] = None
    eval_loss: Optional[float] = None
    runtime_seconds: Optional[float] = None
    total_steps: Optional[int] = None

    def reset(self) -> None:
        self.__init__()  # type: ignore[misc]


class AppState:
    """
    Singleton holding all mutable application state.

    Thread-safe for the fields touched by the background training thread.
    """

    def __init__(self) -> None:
        # Device
        self.device: torch.device = torch.device("cpu")
        self.mps_available: bool = False
        self.device_message: str = ""

        # Model
        self.model: Any = None
        self.tokenizer: Any = None
        self.model_id: str = ""
        self.model_loaded: bool = False
        self.total_params: int = 0

        # LoRA
        self.lora_applied: bool = False
        self.target_modules: List[str] = []
        self.trainable_params: int = 0
        self.trainable_pct: float = 0.0

        # Dataset
        self.train_dataset: Any = None
        self.eval_dataset: Any = None
        self.dataset_name: str = ""
        self.dataset_loaded: bool = False
        self.train_samples: int = 0
        self.eval_samples: int = 0

        # Training
        self.training: TrainingProgress = TrainingProgress()
        self.trainer: Any = None
        self.output_name: str = ""
        self.log_history: List[Dict[str, Any]] = []

        # Thread safety for training updates
        self._lock = threading.Lock()

    def update_training(self, **kwargs: Any) -> None:
        """Thread-safe update of training progress fields."""
        with self._lock:
            for k, v in kwargs.items():
                setattr(self.training, k, v)

    def read_training(self) -> Dict[str, Any]:
        """Thread-safe snapshot of training progress."""
        with self._lock:
            return {
                "is_running": self.training.is_running,
                "current_step": self.training.current_step,
                "max_steps": self.training.max_steps,
                "losses": list(self.training.losses),
                "eval_losses": list(self.training.eval_losses),
                "latest_log": dict(self.training.latest_log),
                "error": self.training.error,
                "completed": self.training.completed,
                "train_loss": self.training.train_loss,
                "eval_loss": self.training.eval_loss,
                "runtime_seconds": self.training.runtime_seconds,
                "total_steps": self.training.total_steps,
            }


# Module-level singleton — imported by all routes.
app_state = AppState()
