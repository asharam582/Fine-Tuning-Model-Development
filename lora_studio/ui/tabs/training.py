"""
Training tab: configure hyperparameters, run training with live metrics.
"""

import streamlit as st
from lora_studio.core import get_training_args, create_trainer, plot_training_metrics
from lora_studio.config import (
    DEFAULT_NUM_EPOCHS,
    DEFAULT_BATCH_SIZE,
    DEFAULT_GRAD_ACCUM,
    DEFAULT_LEARNING_RATE,
    LEARNING_RATE_OPTIONS,
)
from ..callbacks import StreamlitProgressCallback


def render_training_tab() -> None:
    """Render the Training tab."""
    st.header("🎓 Model Training")

    if not st.session_state.get("lora_applied", False):
        st.warning("⚠️ Complete the setup in the Setup tab first!")
        return

    output_name = _render_training_params()

    st.divider()

    if st.button("🚀 Start Training", type="primary", use_container_width=True):
        _run_training(output_name)

    if st.session_state.training_complete and st.session_state.trainer:
        _render_post_training_analysis()


def _render_training_params() -> str:
    """Render training hyperparameter widgets. Returns the output model name."""
    st.subheader("⚙️ Training Parameters")

    col1, col2 = st.columns(2)

    with col1:
        num_epochs = st.slider(
            "Epochs",
            min_value=1,
            max_value=10,
            value=DEFAULT_NUM_EPOCHS,
            help="Number of complete passes through the dataset",
            key="widget_num_epochs",
        )
        batch_size = st.slider(
            "Batch size",
            min_value=1,
            max_value=16,
            value=DEFAULT_BATCH_SIZE,
            step=1,
            help="Reduce if you have memory issues",
            key="widget_batch_size",
        )

    with col2:
        gradient_accumulation = st.slider(
            "Gradient accumulation steps",
            min_value=1,
            max_value=16,
            value=DEFAULT_GRAD_ACCUM,
            step=1,
            help="Simulates larger batch sizes",
            key="widget_gradient_accumulation",
        )
        learning_rate = st.select_slider(
            "Learning rate",
            options=LEARNING_RATE_OPTIONS,
            value=DEFAULT_LEARNING_RATE,
            help="Learning speed",
            key="widget_learning_rate",
        )

    output_name = st.text_input(
        label="Output model name",
        value="",
        placeholder="my-finetuned-model",
        help="Name to save the fine-tuned model",
        key="widget_output_name",
    )

    st.session_state.num_epochs = num_epochs
    st.session_state.batch_size = batch_size
    st.session_state.gradient_accumulation = gradient_accumulation
    st.session_state.learning_rate = learning_rate
    st.session_state.output_name = output_name

    st.info(f"**Effective Batch Size:** {batch_size * gradient_accumulation}")

    return output_name


def _run_training(output_name: str) -> None:
    """Build the trainer and run training with live progress reporting."""
    if not output_name or output_name.strip() == "":
        st.error("❌ Please enter an output model name before starting training!")
        return

    st.session_state.training_started = True

    try:
        training_args = get_training_args(
            output_dir=f"./{output_name}-finetuned",
            num_epochs=st.session_state.num_epochs,
            batch_size=st.session_state.batch_size,
            gradient_accumulation_steps=st.session_state.gradient_accumulation,
            learning_rate=st.session_state.learning_rate,
        )

        # Live progress placeholders, updated during training by the callback.
        progress_bar = st.progress(0.0)
        status_text = st.empty()
        chart_area = st.empty()
        status_text.text("🔄 Training in progress...")

        progress_callback = StreamlitProgressCallback(
            progress_bar, status_text, chart_area
        )

        trainer = create_trainer(
            model=st.session_state.model,
            tokenizer=st.session_state.tokenizer,
            train_dataset=st.session_state.train_dataset,
            eval_dataset=st.session_state.eval_dataset,
            training_args=training_args,
            callbacks=[progress_callback],
        )
        st.session_state.trainer = trainer

        train_result = trainer.train()

        progress_bar.progress(1.0)
        status_text.text("✅ Training completed!")

        st.session_state.training_complete = True
        st.session_state.train_result = train_result

        st.success("🎉 Training completed successfully!")

        col1, col2, col3 = st.columns(3)
        col1.metric("Training Loss", f"{train_result.training_loss:.4f}")
        col2.metric("Steps", train_result.global_step)
        col3.metric("Time (s)", f"{train_result.metrics['train_runtime']:.1f}")

        eval_results = trainer.evaluate()
        st.metric("Validation Loss", f"{eval_results['eval_loss']:.4f}")

        if len(trainer.state.log_history) > 0:
            st.markdown("### 📊 Training Metrics")
            fig = plot_training_metrics(trainer.state.log_history)
            st.plotly_chart(fig, use_container_width=True)

    except (ValueError, RuntimeError, OSError) as e:
        st.error(f"❌ Training error: {str(e)}")
    except KeyboardInterrupt:
        st.warning("⚠️ Training interrupted by user")


def _render_post_training_analysis() -> None:
    """Show train/eval loss gap and an overfitting verdict."""
    st.divider()
    st.subheader("📈 Post-Training Analysis")

    history = st.session_state.trainer.state.log_history
    train_losses = [e["loss"] for e in history if "loss" in e]
    eval_losses = [e["eval_loss"] for e in history if "eval_loss" in e]

    if train_losses and eval_losses:
        gap = eval_losses[-1] - train_losses[-1]

        col1, col2, col3 = st.columns(3)
        col1.metric("Final Train Loss", f"{train_losses[-1]:.4f}")
        col2.metric("Final Eval Loss", f"{eval_losses[-1]:.4f}")
        col3.metric("Gap", f"{gap:.4f}")

        if gap < 0.1:
            st.success("✅ Great! No significant overfitting")
        elif gap < 0.3:
            st.warning("⚠️ Slight overfitting, but acceptable")
        else:
            st.error("❌ Overfitting! Consider reducing epochs or increasing dropout")
