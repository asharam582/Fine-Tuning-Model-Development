"""
Setup tab: model loading, dataset preparation, and LoRA configuration.
"""

import streamlit as st
import torch
from lora_studio.core import (
    load_model_and_tokenizer,
    prepare_dataset,
    find_target_modules,
    create_lora_config,
    apply_lora_to_model,
)
from lora_studio.config import (
    MODEL_PRESETS,
    DATASET_PRESETS,
    DEFAULT_TEXT_COLUMN,
    DEFAULT_NUM_SAMPLES,
    DEFAULT_MAX_LENGTH,
    DEFAULT_LORA_R,
    DEFAULT_LORA_ALPHA,
    DEFAULT_LORA_DROPOUT,
)


def render_setup_tab(device: torch.device) -> None:
    """Render the Setup tab."""
    st.header("📋 Setup and Preparation")

    col1, col2 = st.columns(2)

    with col1:
        _render_model_config(device)

    with col2:
        _render_dataset_config()

    st.divider()

    if st.session_state.model_loaded:
        _render_lora_config()


def _render_model_config(device: torch.device) -> None:
    """Model selection and loading."""
    st.subheader("🤖 Model Configuration")

    model_selection_type = st.radio(
        "Selection mode",
        ["Preset", "Custom"],
        horizontal=True,
        help="Choose a preset model or enter a custom path",
        key="model_selection_type",
    )

    if model_selection_type == "Preset":
        model_name = st.selectbox(
            "Select base model",
            MODEL_PRESETS,
            help="Smaller models (1B) are faster but less capable",
            key="model_name_preset",
        )
    else:
        model_name = st.text_input(
            "HuggingFace model path",
            value="",
            help="Enter the model path (e.g., 'meta-llama/Llama-3.2-1B' or 'gpt2')",
            placeholder="username/model-name",
            key="model_name_custom",
        )

    st.session_state.model_name = model_name

    st.markdown("---")

    if st.button("Load Model and Tokenizer", type="primary", use_container_width=True):
        model_name = st.session_state.get("model_name", "")
        if not model_name:
            st.error("❌ Please select a model first!")
        else:
            try:
                with st.spinner(f"Loading model {model_name}..."):
                    model, tokenizer = load_model_and_tokenizer(model_name, device)
                    st.session_state.model = model
                    st.session_state.tokenizer = tokenizer
                    st.session_state.model_loaded = True

                    total_params = sum(p.numel() for p in model.parameters())

                    st.success("✅ Model loaded successfully!")
                    st.metric("Total parameters", f"{total_params:,}")

            except (ValueError, OSError, RuntimeError) as e:
                st.error(f"❌ Loading error: {str(e)}")
            except ImportError as e:
                st.error(f"❌ Import error: {str(e)} - Check dependencies")


def _render_dataset_config() -> None:
    """Dataset selection and tokenization."""
    st.subheader("📊 Dataset Configuration")

    dataset_selection_type = st.radio(
        "Dataset selection mode",
        ["Preset", "Custom"],
        horizontal=True,
        help="Choose a preset dataset or enter a custom path",
        key="dataset_selection_type",
    )

    if dataset_selection_type == "Preset":
        dataset_name = st.selectbox(
            "Select dataset",
            DATASET_PRESETS,
            help="IMDB: movie reviews, AG News: news articles, "
            "Rotten Tomatoes: short film reviews (all use the 'text' column)",
            key="dataset_name_preset",
        )
    else:
        dataset_name = st.text_input(
            "HuggingFace dataset path",
            value="",
            help="Enter the dataset path (e.g., 'squad', 'glue/mrpc', 'wikipedia')",
            placeholder="username/dataset-name or dataset-name",
            key="dataset_name_custom",
        )

    text_column = st.text_input(
        "Text column",
        value=DEFAULT_TEXT_COLUMN,
        help="Name of the dataset column to train on (e.g. 'text', 'sentence')",
        key="widget_text_column",
    )

    num_samples = st.slider(
        "Number of samples",
        min_value=100,
        max_value=10000,
        value=DEFAULT_NUM_SAMPLES,
        step=100,
        help="More samples = longer training but better results",
        key="widget_num_samples",
    )

    max_length = st.slider(
        "Max sequence length",
        min_value=128,
        max_value=1024,
        value=DEFAULT_MAX_LENGTH,
        step=128,
        help="Longer sequences require more memory",
        key="widget_max_length",
    )

    st.session_state.dataset_name = dataset_name
    st.session_state.text_column = text_column
    st.session_state.num_samples = num_samples
    st.session_state.max_length = max_length

    st.markdown("---")

    if st.button("Load Dataset", type="primary", use_container_width=True):
        if not st.session_state.model_loaded:
            st.warning("⚠️ Load the model first!")
        else:
            dataset_name = st.session_state.get("dataset_name", "")
            text_column = st.session_state.get("text_column", DEFAULT_TEXT_COLUMN)
            num_samples = st.session_state.get("num_samples", DEFAULT_NUM_SAMPLES)
            max_length = st.session_state.get("max_length", DEFAULT_MAX_LENGTH)

            if not dataset_name:
                st.error("❌ Please select a dataset first!")
            else:
                try:
                    with st.spinner(f"Loading dataset {dataset_name}..."):
                        train_ds, eval_ds, _ = prepare_dataset(
                            dataset_name,
                            num_samples,
                            st.session_state.tokenizer,
                            max_length,
                            text_column,
                        )
                        st.session_state.train_dataset = train_ds
                        st.session_state.eval_dataset = eval_ds
                        st.session_state.dataset_loaded = True

                        st.success("✅ Dataset loaded and tokenized!")
                        col_a, col_b = st.columns(2)
                        col_a.metric("Training samples", len(train_ds))
                        col_b.metric("Validation samples", len(eval_ds))

                except (ValueError, KeyError, OSError) as e:
                    st.error(f"❌ Error: {str(e)}")
                except ImportError as e:
                    st.error(f"❌ Import error: {str(e)}")


def _render_lora_config() -> None:
    """LoRA hyperparameters and application."""
    st.subheader("🔧 LoRA Configuration")

    col1, col2, col3 = st.columns(3)

    with col1:
        lora_r = st.slider(
            "Rank (r)",
            min_value=4,
            max_value=64,
            value=DEFAULT_LORA_R,
            step=4,
            help="LoRA matrix dimension. Higher = more parameters",
            key="widget_lora_r",
        )

    with col2:
        lora_alpha = st.slider(
            "Alpha",
            min_value=8,
            max_value=128,
            value=DEFAULT_LORA_ALPHA,
            step=8,
            help="Scaling factor. Generally alpha = 2 × r",
            key="widget_lora_alpha",
        )

    with col3:
        lora_dropout = st.slider(
            "Dropout",
            min_value=0.0,
            max_value=0.2,
            value=DEFAULT_LORA_DROPOUT,
            step=0.05,
            help="Dropout for regularization",
            key="widget_lora_dropout",
        )

    st.session_state.lora_r = lora_r
    st.session_state.lora_alpha = lora_alpha
    st.session_state.lora_dropout = lora_dropout

    st.markdown("---")

    if st.button(
        "Apply LoRA to Model", type="primary", use_container_width=True, icon="🔧"
    ):
        lora_r = st.session_state.get("lora_r", DEFAULT_LORA_R)
        lora_alpha = st.session_state.get("lora_alpha", DEFAULT_LORA_ALPHA)
        lora_dropout = st.session_state.get("lora_dropout", DEFAULT_LORA_DROPOUT)

        try:
            with st.spinner("Applying LoRA..."):
                target_modules = find_target_modules(st.session_state.model)
                st.info(f"**Target modules:** {', '.join(target_modules)}")

                lora_config = create_lora_config(
                    lora_r, lora_alpha, lora_dropout, target_modules
                )

                st.session_state.model = apply_lora_to_model(
                    st.session_state.model, lora_config
                )
                st.session_state.lora_applied = True

            st.success("✅ LoRA applied successfully!")

            st.subheader("📈 Parameters")
            trainable = sum(
                p.numel()
                for p in st.session_state.model.parameters()
                if p.requires_grad
            )
            total = sum(p.numel() for p in st.session_state.model.parameters())

            col1, col2, col3 = st.columns(3)
            col1.metric("Total", f"{total:,}")
            col2.metric("Trainable", f"{trainable:,}")
            col3.metric("% Trainable", f"{(trainable / total * 100):.2f}%")

        except (ValueError, RuntimeError, AttributeError) as e:
            st.error(f"❌ Error: {str(e)}")
        except ImportError as e:
            st.error(f"❌ PEFT error: {str(e)} - Check PEFT installation")
