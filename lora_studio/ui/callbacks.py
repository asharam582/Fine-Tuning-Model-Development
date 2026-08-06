"""
Streamlit-aware training callbacks.

Lives in the frontend layer because it writes to Streamlit UI elements. The
backend stays Streamlit-free and only accepts generic `TrainerCallback`s.
"""

from typing import List
from transformers import TrainerCallback


class StreamlitProgressCallback(TrainerCallback):
    """
    Stream live training metrics into Streamlit placeholders.

    The HuggingFace `Trainer` fires `on_log` every `logging_steps`; because
    training runs on Streamlit's main thread, updating placeholder widgets from
    here repaints the UI between steps, giving real progress instead of a bar
    that only fills in once training has finished.
    """

    def __init__(self, progress_bar, status_text, chart_area) -> None:
        self.progress_bar = progress_bar
        self.status_text = status_text
        self.chart_area = chart_area
        self.train_losses: List[float] = []

    def on_log(self, args, state, control, logs=None, **kwargs) -> None:
        logs = logs or {}

        # Progress fraction (0.0–1.0) from steps completed
        if state.max_steps:
            fraction = min(state.global_step / state.max_steps, 1.0)
            self.progress_bar.progress(fraction)

        # Status line — show current step and latest training loss if present
        if "loss" in logs:
            self.train_losses.append(logs["loss"])
            self.status_text.text(
                f"🔄 Step {state.global_step}/{state.max_steps} "
                f"— loss: {logs['loss']:.4f}"
            )
            # Live loss curve as it trains
            self.chart_area.line_chart({"training_loss": self.train_losses})
        elif "eval_loss" in logs:
            self.status_text.text(
                f"🔎 Step {state.global_step}/{state.max_steps} "
                f"— eval loss: {logs['eval_loss']:.4f}"
            )
