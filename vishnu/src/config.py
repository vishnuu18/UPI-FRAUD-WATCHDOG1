"""
Shared configuration constants and paths for the Fraud Watchdog project.
"""

from pathlib import Path

# Project root directory (parent of src/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Core directories
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Dataset file paths
UPI_DATA_PATH = DATA_DIR / "upi_transactions.csv"
KAGGLE_CARD_DATA_PATH = DATA_DIR / "creditcard.csv"
KAGGLE_DOWNLOAD_URL = "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"

# Reproducibility seed
RANDOM_SEED = 42

# Synthetic UPI dataset parameters
UPI_N_SAMPLES = 100_000
UPI_FRAUD_RATE = 0.01

UPI_FEATURE_COLUMNS = [
    "amount",
    "hour",
    "is_new_payee",
    "device_changed",
    "location_jump_km",
    "txns_last_1hr",
    "amount_vs_avg",
]
UPI_TARGET_COLUMN = "is_fraud"
UPI_ID_COLUMN = "txn_id"

# Kaggle Credit Card dataset columns
CARD_FEATURE_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
CARD_TARGET_COLUMN = "Class"

# Default business cost parameters
DEFAULT_COST_MISSED_FRAUD = 10000.0
DEFAULT_COST_FALSE_ALARM = 50.0


def ensure_directories() -> None:
    """Create data, models, and reports directories if they do not exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
