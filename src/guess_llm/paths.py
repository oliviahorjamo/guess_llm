import os
from pathlib import Path


DATA_PATH = Path(os.environ.get('THESIS_DATA_DIR', 'guess_llm')).expanduser()

SAVED_MODELS_PATH = Path(os.environ.get('THESIS_SAVED_MODELS_DIR', 'guess_llm')).expanduser()