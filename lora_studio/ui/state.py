"""
Streamlit session-state initialization.
"""

import streamlit as st


def init_session_state() -> None:
    """Initialize session state variables."""
    defaults = {
        "training_started": False,
        "training_complete": False,
        "model_loaded": False,
        "device": None,
        "trainer": None,
        "model": None,
        "tokenizer": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
