"""
🚀 LoRA Fine-Tuning Studio
Streamlit app for fine-tuning LLMs with LoRA on Apple Silicon (MPS).
"""

import streamlit as st

from lora_studio.ui import (
    init_session_state,
    render_sidebar,
    render_setup_tab,
    render_training_tab,
    render_testing_tab,
    render_export_tab,
)

# Set page config
st.set_page_config(
    page_title="LoRA Fine-Tuning Studio",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialize
init_session_state()

# =============================================================================
# SIDEBAR - System Info
# =============================================================================

render_sidebar()

# =============================================================================
# MAIN AREA
# =============================================================================

st.title("🚀 LoRA Fine-Tuning Studio")
st.subheader("Fine-tuning LLMs on Apple Silicon with LoRA and MPS")

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(["📋 Setup", "🎓 Training", "🧪 Testing", "💾 Export"])

# =============================================================================
# RENDER TABS
# =============================================================================

with tab1:
    render_setup_tab(device=st.session_state.device)

with tab2:
    render_training_tab()

with tab3:
    render_testing_tab(device=st.session_state.device)

with tab4:
    render_export_tab()

# =============================================================================
# FOOTER
# =============================================================================

st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #666;'>
        <p>🚀 LoRA Fine-Tuning Studio | Built by Asharam Khatik</p>
        <p>Powered by 🤗 Transformers, PEFT, and Apple MPS</p>
    </div>
    """,
    unsafe_allow_html=True,
)
