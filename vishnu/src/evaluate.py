"""
Evaluate all trained fraud detection models, generate reports & charts,
and compute optimal alert thresholds (max F1 and minimum total business cost).

Run standalone from project root:
    python src/evaluate.py
    python src/evaluate.py --dataset card
"""

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

# Allow running directly as `python src/evaluate.py` from project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DEFAULT_COST_FALSE_ALARM,
    DEFAULT_COST_MISSED_FRAUD,
    MODELS_DIR,
    REPORTS_DIR,
    ensure_directories,
)
from src.train import train_all_models


def compute_threshold_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    cost_missed_fraud: float = DEFAULT_COST_MISSED_FRAUD,
    cost_false_alarm: float = DEFAULT_COST_FALSE_ALARM,
) -> Dict[str, Any]:
    """Compute classification metrics and business cost at a given threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    total_cost = float(fn * cost_missed_fraud + fp * cost_false_alarm)

    return {
        "threshold": round(float(threshold), 2),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "total_cost": total_cost,
    }


def analyze_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cost_missed_fraud: float = DEFAULT_COST_MISSED_FRAUD,
    cost_false_alarm: float = DEFAULT_COST_FALSE_ALARM,
) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, Any]]:
    """
    Sweep thresholds from 0.01 to 0.99 (step 0.01) and find:
      1. Best threshold maximizing F1 score
      2. Best threshold minimizing total cost = FN*cost_missed + FP*cost_false_alarm
    """
    thresholds = np.round(np.arange(0.01, 1.00, 0.01), 2)
    rows = [
        compute_threshold_metrics(
            y_true,
            y_prob,
            t,
            cost_missed_fraud=cost_missed_fraud,
            cost_false_alarm=cost_false_alarm,
        )
        for t in thresholds
    ]
    sweep_df = pd.DataFrame(rows)

    best_f1_row = sweep_df.loc[sweep_df["f1"].idxmax()].to_dict()
    min_cost_row = sweep_df.loc[sweep_df["total_cost"].idxmin()].to_dict()
    return sweep_df, best_f1_row, min_cost_row


def save_evaluation_charts(
    y_test: np.ndarray,
    test_probabilities: Dict[str, np.ndarray],
    best_model_name: str,
    best_threshold: float,
    reports_dir: Path = REPORTS_DIR,
) -> None:
    """Save PR curve, ROC curve, confusion matrix, and score distribution charts."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("dark_background")

    # 1. Precision-Recall Curve (all models)
    fig, ax = plt.subplots(figsize=(9, 6))
    for name, y_prob in test_probabilities.items():
        precision, recall, _ = precision_recall_curve(y_test, y_prob)
        ap = average_precision_score(y_test, y_prob)
        lw = 2.6 if name == best_model_name else 1.5
        ax.plot(recall, precision, linewidth=lw, label=f"{name} (PR-AUC={ap:.4f})")

    baseline = y_test.mean()
    ax.axhline(baseline, linestyle="--", color="gray", alpha=0.8, label=f"Baseline ({baseline:.4f})")
    ax.set_title("Precision-Recall Curve Comparison", fontsize=13, fontweight="bold")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.grid(alpha=0.2)
    ax.legend(loc="lower left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(reports_dir / "pr_curve.png", dpi=150)
    plt.close(fig)

    # 2. ROC Curve (all models)
    fig, ax = plt.subplots(figsize=(9, 6))
    for name, y_prob in test_probabilities.items():
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        lw = 2.6 if name == best_model_name else 1.5
        ax.plot(fpr, tpr, linewidth=lw, label=f"{name} (ROC-AUC={auc:.4f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", alpha=0.8, label="Random (0.5000)")
    ax.set_title("ROC Curve Comparison", fontsize=13, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(reports_dir / "roc_curve.png", dpi=150)
    plt.close(fig)

    # 3. Confusion Matrix Heatmap (Best Model at Optimal F1 Threshold)
    best_probs = test_probabilities[best_model_name]
    y_pred_best = (best_probs >= best_threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred_best, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt=",d",
        cmap="YlGnBu",
        xticklabels=["Normal (0)", "Fraud (1)"],
        yticklabels=["Normal (0)", "Fraud (1)"],
        ax=ax,
        cbar=False,
    )
    ax.set_title(
        f"Confusion Matrix - {best_model_name}\n(Threshold = {best_threshold:.2f})",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    fig.tight_layout()
    fig.savefig(reports_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 4. Score Distribution (Normal vs Fraud for Best Model)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    normal_scores = best_probs[y_test == 0]
    fraud_scores = best_probs[y_test == 1]

    ax.hist(
        normal_scores,
        bins=50,
        density=True,
        alpha=0.65,
        color="#00D4AA",
        label=f"Normal (n={len(normal_scores):,})",
    )
    ax.hist(
        fraud_scores,
        bins=50,
        density=True,
        alpha=0.65,
        color="#FF4B4B",
        label=f"Fraud (n={len(fraud_scores):,})",
    )
    ax.axvline(
        best_threshold,
        color="#FFD166",
        linestyle="--",
        linewidth=2,
        label=f"Threshold = {best_threshold:.2f}",
    )
    ax.set_title(
        f"Fraud Probability Score Distribution - {best_model_name}",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Predicted Fraud Probability")
    ax.set_ylabel("Density")
    ax.set_xlim([0.0, 1.0])
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(reports_dir / "score_distribution.png", dpi=150)
    plt.close(fig)


def evaluate_models(
    dataset_choice: str = "upi",
    cost_missed_fraud: float = DEFAULT_COST_MISSED_FRAUD,
    cost_false_alarm: float = DEFAULT_COST_FALSE_ALARM,
    retrain_if_missing: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate every trained model on the test set, save comparison CSV and charts,
    and identify optimal thresholds for max F1 and minimum total cost.
    """
    ensure_directories()
    ds_artifacts_path = MODELS_DIR / f"{dataset_choice}_training_artifacts.joblib"
    default_artifacts_path = MODELS_DIR / "training_artifacts.joblib"

    if ds_artifacts_path.exists():
        artifacts = joblib.load(ds_artifacts_path)
    elif dataset_choice == "upi" and default_artifacts_path.exists():
        artifacts = joblib.load(default_artifacts_path)
    elif retrain_if_missing:
        print(f"[Evaluate] No saved models found for '{dataset_choice}'. Running training...")
        artifacts = train_all_models(dataset_choice=dataset_choice)
    else:
        raise FileNotFoundError(f"Training artifacts not found for dataset '{dataset_choice}'.")

    y_test = artifacts["y_test"]
    test_probabilities = artifacts["test_probabilities"]
    best_model_name = artifacts["best_model_name"]
    meta = artifacts["meta"]

    records = []
    print("=" * 84)
    print(f"[Evaluate] Model Evaluation Summary ({meta['dataset_label']})")
    print("=" * 84)

    for name, y_prob in test_probabilities.items():
        y_pred_default = (y_prob >= 0.50).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred_default, labels=[0, 1]).ravel()
        precision = float(precision_score(y_test, y_pred_default, zero_division=0))
        recall = float(recall_score(y_test, y_pred_default, zero_division=0))
        f1 = float(f1_score(y_test, y_pred_default, zero_division=0))
        roc_auc = float(roc_auc_score(y_test, y_prob))
        pr_auc = float(average_precision_score(y_test, y_prob))

        records.append(
            {
                "Model": name,
                "Precision": round(precision, 4),
                "Recall": round(recall, 4),
                "F1": round(f1, 4),
                "ROC_AUC": round(roc_auc, 4),
                "PR_AUC": round(pr_auc, 4),
                "TN": int(tn),
                "FP": int(fp),
                "FN": int(fn),
                "TP": int(tp),
                "Confusion_Matrix": f"[[{tn}, {fp}], [{fn}, {tp}]]",
            }
        )

    comparison_df = (
        pd.DataFrame(records)
        .sort_values(by="PR_AUC", ascending=False)
        .reset_index(drop=True)
    )

    print(
        comparison_df[
            ["Model", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC", "TP", "FP", "FN", "TN"]
        ].to_string(index=False)
    )
    print("-" * 84)

    # Threshold optimization on the best model (by PR-AUC)
    best_probs = test_probabilities[best_model_name]
    sweep_df, best_f1_info, min_cost_info = analyze_thresholds(
        y_test,
        best_probs,
        cost_missed_fraud=cost_missed_fraud,
        cost_false_alarm=cost_false_alarm,
    )

    print(f"[Evaluate] Best Model (by PR-AUC): {best_model_name}")
    print(
        f"[Evaluate] Best Threshold (Max F1): threshold={best_f1_info['threshold']:.2f} | "
        f"F1={best_f1_info['f1']:.4f} | Precision={best_f1_info['precision']:.4f} | "
        f"Recall={best_f1_info['recall']:.4f} | Cost={best_f1_info['total_cost']:,.0f}"
    )
    print(
        f"[Evaluate] Best Threshold (Min Cost): threshold={min_cost_info['threshold']:.2f} | "
        f"Cost={min_cost_info['total_cost']:,.0f} (FN={int(min_cost_info['fn'])}, "
        f"FP={int(min_cost_info['fp'])}) | F1={min_cost_info['f1']:.4f}"
    )

    # Save CSV reports and PNG charts
    comparison_csv_path = REPORTS_DIR / "model_comparison.csv"
    ds_comparison_csv_path = REPORTS_DIR / f"{meta['dataset_key']}_model_comparison.csv"
    comparison_df.to_csv(comparison_csv_path, index=False)
    comparison_df.to_csv(ds_comparison_csv_path, index=False)

    sweep_df.to_csv(REPORTS_DIR / "threshold_analysis.csv", index=False)
    thresholds_summary = {
        "dataset": meta["dataset_label"],
        "best_model": best_model_name,
        "cost_missed_fraud": cost_missed_fraud,
        "cost_false_alarm": cost_false_alarm,
        "best_f1_threshold": best_f1_info,
        "min_cost_threshold": min_cost_info,
    }
    with open(REPORTS_DIR / "best_thresholds.json", "w", encoding="utf-8") as f:
        json.dump(thresholds_summary, f, indent=2)

    save_evaluation_charts(
        y_test=y_test,
        test_probabilities=test_probabilities,
        best_model_name=best_model_name,
        best_threshold=float(best_f1_info["threshold"]),
        reports_dir=REPORTS_DIR,
    )

    print(f"[Evaluate] Saved model comparison CSV to {comparison_csv_path}")
    print(f"[Evaluate] Saved PR, ROC, confusion matrix, and score distribution charts to {REPORTS_DIR}")

    return {
        "comparison_df": comparison_df,
        "sweep_df": sweep_df,
        "best_f1_info": best_f1_info,
        "min_cost_info": min_cost_info,
        "artifacts": artifacts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained fraud detection models.")
    parser.add_argument(
        "--dataset",
        choices=["upi", "card"],
        default="upi",
        help="Dataset to evaluate ('upi' or 'card').",
    )
    parser.add_argument(
        "--cost-missed",
        type=float,
        default=DEFAULT_COST_MISSED_FRAUD,
        help="Cost of 1 missed fraud (FN). Default: 10000.",
    )
    parser.add_argument(
        "--cost-false-alarm",
        type=float,
        default=DEFAULT_COST_FALSE_ALARM,
        help="Cost of 1 false alarm (FP). Default: 50.",
    )
    args = parser.parse_args()
    evaluate_models(
        dataset_choice=args.dataset,
        cost_missed_fraud=args.cost_missed,
        cost_false_alarm=args.cost_false_alarm,
    )


if __name__ == "__main__":
    main()
