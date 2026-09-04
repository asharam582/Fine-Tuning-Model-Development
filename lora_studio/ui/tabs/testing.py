"""
Testing tab: generate text from the fine-tuned model.
"""

import streamlit as st
import torch
from lora_studio.config import (
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
)

QUICK_TEST_PROMPTS = [
    "This movie was absolutely",
    "I really enjoyed",
    "The plot was",
    "The acting performance",
]


def render_testing_tab(device: torch.device) -> None:
    """Render the Testing tab."""
    st.header("🧪 Fine-Tuned Model Testing")

    if not st.session_state.training_complete:
        st.warning("⚠️ Complete training first!")
        return

    st.success("✅ Model ready for testing")

    st.subheader("⚙️ Generation Parameters")
    col1, col2, col3 = st.columns(3)
    with col1:
        max_new_tokens = st.slider("Max New Tokens", 20, 200, DEFAULT_MAX_NEW_TOKENS, 10)
    with col2:
        temperature = st.slider("Temperature", 0.1, 2.0, DEFAULT_TEMPERATURE, 0.1)
    with col3:
        top_p = st.slider("Top P", 0.1, 1.0, DEFAULT_TOP_P, 0.05)

    st.divider()

    _render_single_generation(device, max_new_tokens, temperature, top_p)

    st.divider()

    _render_quick_tests(device)


def _generate(device: torch.device, prompt: str, **gen_kwargs) -> str:
    """Tokenize a prompt, generate, and decode. Returns the full decoded text."""
    st.session_state.model.eval()
    inputs = st.session_state.tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = st.session_state.model.generate(
            **inputs,
            pad_token_id=st.session_state.tokenizer.eos_token_id,
            **gen_kwargs,
        )
    return st.session_state.tokenizer.decode(outputs[0], skip_special_tokens=True)


def _render_single_generation(
    device: torch.device, max_new_tokens: int, temperature: float, top_p: float
) -> None:
    """Single free-form prompt generation."""
    st.subheader("💬 Generate Text")

    prompt = st.text_area(
        "Enter prompt",
        value="This movie was absolutely",
        height=100,
        help="The model will complete this text",
    )

    col1, _ = st.columns([1, 4])
    with col1:
        generate_btn = st.button("🎯 Generate", type="primary", use_container_width=True)

    if generate_btn and prompt:
        try:
            with st.spinner("Generating..."):
                generated_text = _generate(
                    device,
                    prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    do_sample=True,
                    top_p=top_p,
                    top_k=50,
                    repetition_penalty=1.1,
                )

            st.subheader("📝 Result")
            st.success(generated_text)

            generated_only = generated_text[len(prompt):].strip()
            st.markdown("**Generated part:**")
            st.code(generated_only, language="text")

        except (ValueError, RuntimeError) as e:
            st.error(f"❌ Generation error: {str(e)}")


def _render_quick_tests(device: torch.device) -> None:
    """Batch generation over a few canned prompts."""
    st.subheader("🎲 Quick Tests")

    if st.button(
        "Generate quick examples",
        type="primary",
        use_container_width=True,
        icon="✨",
    ):
        for i, test_prompt in enumerate(QUICK_TEST_PROMPTS, 1):
            with st.expander(f"Example {i}: '{test_prompt}'"):
                try:
                    result = _generate(
                        device,
                        test_prompt,
                        max_new_tokens=50,
                        temperature=0.7,
                        do_sample=True,
                        top_p=0.9,
                    )
                    st.write(result)
                except (ValueError, RuntimeError) as e:
                    st.error(f"Error: {str(e)}")
