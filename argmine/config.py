"""Project-wide constants and paths."""

from pathlib import Path

# ── label schema (unified 3-class) ──────────────────────────────────────────────
LABEL_NAMES: dict[int, str] = {0: "Other", 1: "Claim", 2: "Evidence"}
NAME_TO_ID:  dict[str, int] = {v: k for k, v in LABEL_NAMES.items()}
NUM_LABELS = len(LABEL_NAMES)

# ── paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR     = PROJECT_ROOT / "data" / "splits"
MODELS_DIR   = PROJECT_ROOT / "models"
REPORTS_DIR  = PROJECT_ROOT / "reports"

# ── modelling defaults ─────────────────────────────────────────────────────────
DEFAULT_MODEL  = "distilbert-base-uncased"
DEFAULT_RUN    = "sentence_clf_distilbert"
MAX_LENGTH     = 128
RANDOM_SEED    = 42
