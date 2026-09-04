"""
Central configuration: presets and default hyperparameters used by the UI.

Keeping these in one place means changing a default or adding a preset is a
one-line edit here rather than a hunt through the UI code.
"""

# --- Presets -----------------------------------------------------------------

# Base models offered in the Setup tab (gated Llama models need `hf login`).
MODEL_PRESETS = [
    "meta-llama/Llama-3.2-1B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct",
]

# Datasets that load by name and expose a "text" column out of the box.
# NOTE: datasets>=5 requires namespaced ids ("namespace/name"); the legacy bare
# aliases ("imdb", "ag_news", ...) no longer resolve and raise HfUriError.
DATASET_PRESETS = [
    "stanfordnlp/imdb",
    "fancyzhx/ag_news",
    "cornell-movie-review-data/rotten_tomatoes",
]
DEFAULT_TEXT_COLUMN = "text"

# --- Dataset defaults --------------------------------------------------------

DEFAULT_NUM_SAMPLES = 1000
DEFAULT_MAX_LENGTH = 512

# --- LoRA defaults -----------------------------------------------------------

DEFAULT_LORA_R = 16
DEFAULT_LORA_ALPHA = 32
DEFAULT_LORA_DROPOUT = 0.05

# --- Training defaults -------------------------------------------------------

DEFAULT_NUM_EPOCHS = 3
DEFAULT_BATCH_SIZE = 4
DEFAULT_GRAD_ACCUM = 4
DEFAULT_LEARNING_RATE = 2e-4
LEARNING_RATE_OPTIONS = [1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4]

# --- Generation defaults (Testing tab) --------------------------------------

DEFAULT_MAX_NEW_TOKENS = 100
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 0.9
