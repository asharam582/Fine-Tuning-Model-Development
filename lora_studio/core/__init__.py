"""
Core ML utilities: model loading, dataset prep, LoRA, training, visualization.

This layer is UI-agnostic — it never imports Streamlit — so it can be reused
from a notebook, a CLI, or tests.
"""

from .model import load_model_and_tokenizer, check_mps_availability
from .dataset import prepare_dataset
from .lora import find_target_modules, create_lora_config, apply_lora_to_model
from .training import create_trainer, get_training_args
from .visualization import plot_training_metrics

__all__ = [
    "load_model_and_tokenizer",
    "check_mps_availability",
    "prepare_dataset",
    "find_target_modules",
    "create_lora_config",
    "apply_lora_to_model",
    "create_trainer",
    "get_training_args",
    "plot_training_metrics",
]
