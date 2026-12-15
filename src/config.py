"""Project-wide constants and paths."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Online Retail.xlsx"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"

RFM_FEATURES = ["Recency", "Frequency", "Monetary"]
RANDOM_STATE = 42
DEFAULT_K_MIN = 2
DEFAULT_K_MAX = 8
DEFAULT_N_INIT = 20
