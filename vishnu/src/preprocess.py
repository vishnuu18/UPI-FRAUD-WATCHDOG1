"""
Data loading, cleaning, scaling, and stratified 80/20 train-test split.

Supports:
  - Synthetic UPI dataset (`data/upi_transactions.csv`)
  - Kaggle Credit Card Fraud dataset (`data/creditcard.csv`) with automatic
    fallback to synthetic UPI data if `creditcard.csv` is missing.

Run standalone from project root:
    python src/preprocess.py
    python src/preprocess.py --dataset card
"""

import argparse
from pathlib import Path
import sys
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Allow running directly as `python src/preprocess.py` from project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CARD_FEATURE_COLUMNS,
    CARD_TARGET_COLUMN,
    DATA_DIR,
    KAGGLE_CARD_DATA_PATH,
    KAGGLE_DOWNLOAD_URL,
    MODELS_DIR,
    RANDOM_SEED,
    UPI_DATA_PATH,
    UPI_FEATURE_COLUMNS,
    UPI_ID_COLUMN,
    UPI_TARGET_COLUMN,
    ensure_directories,
)
from src.generate_upi_data import generate_upi_dataset


def load_dataset(dataset_choice: str = "upi") -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Load either the synthetic UPI dataset or the Kaggle Credit Card dataset.

    If `dataset_choice == "card"` and `data/creditcard.csv` is missing, prints
    a clear message with the Kaggle download link and falls back to synthetic UPI data.
    """
    ensure_directories()
    choice = dataset_choice.lower().strip()
    fallback_used = False

    if choice == "card":
        if KAGGLE_CARD_DATA_PATH.exists():
            print(f"[Preprocess] Loading Kaggle Credit Card dataset from {KAGGLE_CARD_DATA_PATH}")
            df = pd.read_csv(KAGGLE_CARD_DATA_PATH)
            expected_cols = set(CARD_FEATURE_COLUMNS + [CARD_TARGET_COLUMN])
            missing_cols = expected_cols - set(df.columns)
            if missing_cols:
                raise ValueError(
                    f"Kaggle dataset is missing expected columns: {sorted(missing_cols)}"
                )
            meta = {
                "dataset_key": "card",
                "dataset_label": "Kaggle Credit Card Fraud",
                "feature_columns": list(CARD_FEATURE_COLUMNS),
                "target_column": CARD_TARGET_COLUMN,
                "id_column": None,
                "fallback_used": False,
                "source_path": str(KAGGLE_CARD_DATA_PATH),
            }
            return df, meta

        print("=" * 72)
        print("[Preprocess] NOTICE: Kaggle dataset not found at:")
        print(f"  {KAGGLE_CARD_DATA_PATH}")
        print("Download it from Kaggle:")
        print(f"  {KAGGLE_DOWNLOAD_URL}")
        print("Place 'creditcard.csv' inside the 'data/' folder to use it.")
        print("Falling back to synthetic UPI transaction data...")
        print("=" * 72)
        fallback_used = True
        choice = "upi"

    if not UPI_DATA_PATH.exists():
        print(f"[Preprocess] {UPI_DATA_PATH} not found. Generating synthetic UPI data...")
        generate_upi_dataset(output_path=UPI_DATA_PATH)

    print(f"[Preprocess] Loading synthetic UPI dataset from {UPI_DATA_PATH}")
    df = pd.read_csv(UPI_DATA_PATH)
    meta = {
        "dataset_key": "upi",
        "dataset_label": "UPI Synthetic (Fallback)" if fallback_used else "UPI Synthetic",
        "feature_columns": list(UPI_FEATURE_COLUMNS),
        "target_column": UPI_TARGET_COLUMN,
        "id_column": UPI_ID_COLUMN,
        "fallback_used": fallback_used,
        "source_path": str(UPI_DATA_PATH),
    }
    return df, meta


def clean_dataset(df: pd.DataFrame, feature_cols: list, target_col: str) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Check for missing values and duplicate rows, and clean them cleanly."""
    initial_rows = len(df)
    missing_count = int(df.isna().sum().sum())
    if missing_count > 0:
        print(f"[Preprocess] Found {missing_count} missing values. Handling missing values...")
        df = df.dropna(subset=[target_col]).copy()
        for col in feature_cols:
            if df[col].isna().any():
                df[col] = df[col].fillna(df[col].median())
    else:
        print("[Preprocess] Missing values check: 0 missing values found.")

    # Check duplicates across features + target (ignoring txn_id if present)
    dup_subset = feature_cols + [target_col]
    duplicate_count = int(df.duplicated(subset=dup_subset).sum())
    if duplicate_count > 0:
        print(f"[Preprocess] Found {duplicate_count} duplicate rows. Removing duplicates...")
        df = df.drop_duplicates(subset=dup_subset).reset_index(drop=True)
    else:
        print("[Preprocess] Duplicate rows check: 0 duplicate rows found.")

    stats = {
        "initial_rows": initial_rows,
        "missing_values_found": missing_count,
        "duplicates_removed": duplicate_count,
        "clean_rows": len(df),
    }
    return df, stats


def preprocess_pipeline(dataset_choice: str = "upi", save_artifacts: bool = True) -> Dict[str, Any]:
    """
    Execute full preprocessing:
      1. Load dataset (with Kaggle fallback)
      2. Check missing values & duplicates
      3. Stratified 80/20 train-test split
      4. Fit StandardScaler on training data only, transform train & test
      5. Optionally save scaler and processed bundle to disk
    """
    ensure_directories()
    df, meta = load_dataset(dataset_choice)
    feature_cols = meta["feature_columns"]
    target_col = meta["target_column"]
    id_col = meta["id_column"]

    df, cleaning_stats = clean_dataset(df, feature_cols, target_col)

    X = df[feature_cols].copy()
    y = df[target_col].astype(int).to_numpy()
    if id_col and id_col in df.columns:
        ids = df[id_col].astype(str).to_numpy()
    else:
        ids = np.array([f"TXN{i:06d}" for i in range(1, len(df) + 1)])

    total_count = len(y)
    fraud_count = int(y.sum())
    normal_count = int(total_count - fraud_count)
    fraud_pct = (fraud_count / total_count) * 100.0

    print(
        f"[Preprocess] Dataset summary -> Total: {total_count:,} | "
        f"Normal: {normal_count:,} | Fraud: {fraud_count:,} ({fraud_pct:.3f}%)"
    )

    # Stratified 80/20 train-test split
    X_train_raw, X_test_raw, y_train, y_test, train_ids, test_ids = train_test_split(
        X,
        y,
        ids,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_SEED,
    )

    # Fit StandardScaler ONLY on training features to prevent data leakage
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    print(
        f"[Preprocess] Stratified 80/20 split -> Train: {len(y_train):,} "
        f"(fraud={int(y_train.sum()):,}), Test: {len(y_test):,} "
        f"(fraud={int(y_test.sum()):,})"
    )

    bundle = {
        "X_train_scaled": X_train_scaled,
        "X_test_scaled": X_test_scaled,
        "X_test_raw": X_test_raw.reset_index(drop=True),
        "y_train": y_train,
        "y_test": y_test,
        "train_ids": train_ids,
        "test_ids": test_ids,
        "scaler": scaler,
        "meta": meta,
        "cleaning_stats": cleaning_stats,
        "overview": {
            "total_transactions": total_count,
            "normal_count": normal_count,
            "fraud_count": fraud_count,
            "fraud_pct": fraud_pct,
        },
    }

    if save_artifacts:
        dataset_key = meta["dataset_key"]
        scaler_path = MODELS_DIR / "scaler.joblib"
        ds_scaler_path = MODELS_DIR / f"{dataset_key}_scaler.joblib"
        processed_path = DATA_DIR / "processed_data.joblib"
        ds_processed_path = DATA_DIR / f"{dataset_key}_processed_data.joblib"

        joblib.dump(scaler, scaler_path)
        joblib.dump(scaler, ds_scaler_path)
        joblib.dump(bundle, processed_path)
        joblib.dump(bundle, ds_processed_path)
        print(f"[Preprocess] Saved scaler to {scaler_path}")
        print(f"[Preprocess] Saved processed split bundle to {processed_path}")

    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess fraud detection dataset.")
    parser.add_argument(
        "--dataset",
        choices=["upi", "card"],
        default="upi",
        help="Dataset to preprocess ('upi' synthetic or 'card' Kaggle creditcard.csv).",
    )
    args = parser.parse_args()
    preprocess_pipeline(dataset_choice=args.dataset, save_artifacts=True)


if __name__ == "__main__":
    main()
