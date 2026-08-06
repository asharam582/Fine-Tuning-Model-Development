"""
Export tab: save the LoRA adapter or merge it into a full model.
"""

import os
import streamlit as st


def _dir_size_mb(path: str) -> float:
    """Total size of files directly under `path`, in megabytes."""
    return sum(
        os.path.getsize(os.path.join(path, f)) for f in os.listdir(path)
    ) / (1024 * 1024)


def render_export_tab() -> None:
    """Render the Export tab."""
    st.header("💾 Export and Save")

    output_name = st.session_state.get("output_name", "")
    model_name = st.session_state.get("model_name", "")

    if not st.session_state.training_complete:
        st.warning("⚠️ Complete training first!")
        return
    if not output_name or output_name.strip() == "":
        st.error(
            "❌ Please enter an output model name in the Training tab before exporting!"
        )
        return

    col1, col2 = st.columns(2)
    with col1:
        _render_save_adapter(output_name, model_name)
    with col2:
        _render_merge_and_save(output_name)

    st.divider()
    _render_comparison()


def _render_save_adapter(output_name: str, model_name: str) -> None:
    """Save just the LoRA adapter weights."""
    st.subheader("💾 Save LoRA Adapter")
    st.info("Save only LoRA adapters (~few MB)", icon="ℹ️")

    adapter_path = f"./{output_name}-finetuned"
    st.text_input("Adapter path", adapter_path, disabled=True, key="adapter_path_input")

    if st.button("Save Adapter", type="primary", use_container_width=True, icon="💾"):
        try:
            st.session_state.model.save_pretrained(adapter_path)
            st.session_state.tokenizer.save_pretrained(adapter_path)

            st.success(f"✅ Adapter saved! Size: {_dir_size_mb(adapter_path):.1f} MB")

            with st.expander("📖 Code to load the adapter"):
                st.code(
                    f"""
                    from transformers import AutoModelForCausalLM, AutoTokenizer
                    from peft import PeftModel

                    # Load base model
                    base_model = AutoModelForCausalLM.from_pretrained("{model_name}")

                    # Load LoRA adapter
                    model = PeftModel.from_pretrained(base_model, "{adapter_path}")

                    # Load tokenizer
                    tokenizer = AutoTokenizer.from_pretrained("{adapter_path}")
                    """,
                    language="python",
                )
        except (ValueError, RuntimeError, OSError) as e:
            st.error(f"❌ Error: {str(e)}")


def _render_merge_and_save(output_name: str) -> None:
    """Merge the adapter into the base model and save the full model."""
    st.markdown("### 🔗 Merge and Save Full Model")
    st.info("Combine adapter with base model (full size)")

    merged_path = f"./{output_name}-merged"
    st.text_input("Merged path", merged_path, disabled=True, key="merged_path_input")

    if st.button("Merge and Save", type="primary", use_container_width=True, icon="🔗"):
        try:
            with st.spinner("Merging..."):
                merged_model = st.session_state.model.merge_and_unload()
                merged_model.save_pretrained(merged_path)
                st.session_state.tokenizer.save_pretrained(merged_path)

            st.success(f"✅ Merged model saved! Size: {_dir_size_mb(merged_path):.1f} MB")

            with st.expander("📖 Code to load the merged model"):
                st.code(
                    f"""
                    from transformers import AutoModelForCausalLM, AutoTokenizer

                    # Load merged model (no PEFT needed)
                    model = AutoModelForCausalLM.from_pretrained("{merged_path}")
                    tokenizer = AutoTokenizer.from_pretrained("{merged_path}")
                    """,
                    language="python",
                )
        except (ValueError, RuntimeError, OSError) as e:
            st.error(f"❌ Error: {str(e)}")


def _render_comparison() -> None:
    """Static adapter-vs-merged comparison table."""
    st.subheader("⚖️ Adapter vs Merged Comparison")

    comparison_data = {
        "Feature": ["File size", "Inference speed", "Flexibility", "Recommended use"],
        "LoRA Adapter": [
            "~few MB",
            "Slightly slower",
            "High (multiple adapters per base model)",
            "Development and experiments",
        ],
        "Merged Model": [
            "~full base model size",
            "Slightly faster",
            "Low (single model)",
            "Production deployment",
        ],
    }
    st.table(comparison_data)
