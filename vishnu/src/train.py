"""
Train imbalanced fraud detection models and save the best model by PR-AUC.

Models trained:
  1. Logistic Regression (class_weight="balanced")
  2. Random Forest (class_weight="balanced")
  3. XGBoost (scale_pos_weight)
  4. Logistic Regression + SMOTE (imblearn Pipeline, training set only)
  5. Random Forest + SMOTE (imblearn Pipeline, training set only)
  6. XGBoost + SMOTE (imblearn Pipeline, training set only)

Run standalone from project root:
    python src/train.py
    python src/train.py --dataset card
"""

import argparse
from pathlib import Path
import sys
import time
from typing import Any, Dict

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

# Allow running directly as `python src/train.py` from project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_DIR, MODELS_DIR, RANDOM_SEED, ensure_directories
from src.preprocess import preprocess_pipeline


def build_models(y_train: np.ndarray) -> Dict[str, Any]:
    """
    Build all 6 candidate models:
      - 3 cost-sensitive / class-weighted models
      - 3 SMOTE oversampling pipelines (SMOTE applied only during .fit())
    """
    n_negative = int((y_train == 0).sum())
    n_positive = int((y_train == 1).sum())
    scale_pos_weight = n_negative / max(n_positive, 1)

    smote = SMOTE(random_state=RANDOM_SEED)

    models = {
        "Logistic Regression (Weighted)": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_SEED,
        ),
        "Random Forest (Weighted)": RandomForestClassifier(
            n_estimators=150,
            max_depth=14,
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_SEED,
        ),
        "XGBoost (Weighted)": XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=scale_pos_weight,
            eval_metric="aucpr",
            n_jobs=-1,
            random_state=RANDOM_SEED,
        ),
        "Logistic Regression + SMOTE": ImbPipeline(
            steps=[
                ("smote", smote),
                (
                    "classifier",
                    LogisticRegression(max_iter=1000, random_state=RANDOM_SEED),
                ),
            ]
        ),
        "Random Forest + SMOTE": ImbPipeline(
            steps=[
                ("smote", smote),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=150,
                        max_depth=14,
                        min_samples_leaf=2,
                        n_jobs=-1,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        ),
        "XGBoost + SMOTE": ImbPipeline(
            steps=[
                ("smote", smote),
                (
                    "classifier",
                    XGBClassifier(
                        n_estimators=200,
                        max_depth=5,
                        learning_rate=0.08,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        eval_metric="aucpr",
                        n_jobs=-1,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        ),
    }
    return models


def train_all_models(dataset_choice: str = "upi") -> Dict[str, Any]:
    """
    Preprocess data (or load preprocessed bundle), train all 6 models,
    select the best model by PR-AUC on the test set, and save artifacts.
    """
    ensure_directories()
    bundle = preprocess_pipeline(dataset_choice=dataset_choice, save_artifacts=True)

    X_train = bundle["X_train_scaled"]
    X_test = bundle["X_test_scaled"]
    y_train = bundle["y_train"]
    y_test = bundle["y_test"]
    meta = bundle["meta"]
    dataset_key = meta["dataset_key"]

    models = build_models(y_train)
    trained_models: Dict[str, Any] = {}
    test_probabilities: Dict[str, np.ndarray] = {}
    pr_auc_scores: Dict[str, float] = {}

    print("-" * 72)
    print(f"[Train] Training 6 models on '{meta['dataset_label']}'...")
    print("-" * 72)

    for name, model in models.items():
        start_time = time.time()
        # SMOTE inside ImbPipeline is applied ONLY to X_train, y_train here
        model.fit(X_train, y_train)
        elapsed = time.time() - start_time

        y_prob = model.predict_proba(X_test)[:, 1]
        pr_auc = float(average_precision_score(y_test, y_prob))

        trained_models[name] = model
        test_probabilities[name] = y_prob
        pr_auc_scores[name] = pr_auc
        print(f"  -> {name:<32} | PR-AUC: {pr_auc:.4f} | Time: {elapsed:.2f}s")

    best_model_name = max(pr_auc_scores, key=pr_auc_scores.get)
    best_model = trained_models[best_model_name]
    best_pr_auc = pr_auc_scores[best_model_name]

    print("-" * 72)
    print(f"[Train] Best Model by PR-AUC: {best_model_name} (PR-AUC = {best_pr_auc:.4f})")

    # Save best model, scaler, and full model bundle to models/
    best_model_path = MODELS_DIR / "best_model.joblib"
    ds_best_model_path = MODELS_DIR / f"{dataset_key}_best_model.joblib"
    scaler_path = MODELS_DIR / "scaler.joblib"
    ds_scaler_path = MODELS_DIR / f"{dataset_key}_scaler.joblib"

    artifacts_bundle = {
        "best_model_name": best_model_name,
        "best_model": best_model,
        "trained_models": trained_models,
        "test_probabilities": test_probabilities,
        "pr_auc_scores": pr_auc_scores,
        "scaler": bundle["scaler"],
        "meta": meta,
        "overview": bundle["overview"],
        "X_test_raw": bundle["X_test_raw"],
        "y_test": y_test,
        "test_ids": bundle["test_ids"],
    }

    artifacts_path = MODELS_DIR / "training_artifacts.joblib"
    ds_artifacts_path = MODELS_DIR / f"{dataset_key}_training_artifacts.joblib"

    joblib.dump(best_model, best_model_path)
    joblib.dump(best_model, ds_best_model_path)
    joblib.dump(bundle["scaler"], scaler_path)
    joblib.dump(bundle["scaler"], ds_scaler_path)
    joblib.dump(artifacts_bundle, artifacts_path)
    joblib.dump(artifacts_bundle, ds_artifacts_path)

    # Also ensure processed_data exists for standalone evaluate.py runs
    joblib.dump(bundle, DATA_DIR / "processed_data.joblib")

    print(f"[Train] Saved best model to {best_model_path}")
    print(f"[Train] Saved scaler to {scaler_path}")
    print(f"[Train] Saved training artifacts to {artifacts_path}")
    return artifacts_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Train fraud detection models.")
    parser.add_argument(
        "--dataset",
        choices=["upi", "card"],
        default="upi",
        help="Dataset to train on ('upi' synthetic or 'card' Kaggle creditcard.csv).",
    )
    args = parser.parse_args()
    train_all_models(dataset_choice=args.dataset)


if __name__ == "__main__":
    main()
