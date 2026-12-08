# UPI / Card Fraud Watchdog – High-Imbalance Alert System

A final-year B.Tech CSE machine learning project designed to detect rare fraudulent transactions (~1% positive class) in UPI and Credit Card payment streams, featuring **cost-sensitive learning**, **SMOTE oversampling pipelines**, **PR-AUC model selection**, **business-cost threshold optimization**, and an interactive **Streamlit dark-theme dashboard**.

---

## Project Overview

In real-world payment systems, fraud represents a tiny fraction of total volume (typically 0.1%–1%). Standard accuracy is misleading on imbalanced datasets because predicting "Normal" for every transaction still yields 99% accuracy while missing 100% of fraud.

**UPI / Card Fraud Watchdog** addresses this challenge by:
1. **Generating realistic synthetic UPI data** (`100,000` transactions, `1%` fraud) with overlapping behavioral features (`amount`, `hour`, `is_new_payee`, `device_changed`, `location_jump_km`, `txns_last_1hr`, `amount_vs_avg`) as well as supporting the **Kaggle Credit Card Fraud dataset** (`data/creditcard.csv`) with automatic fallback.
2. **Preventing data leakage** via a stratified 80/20 train-test split, fitting `StandardScaler` exclusively on training data, and applying `SMOTE` strictly inside an `imblearn` `Pipeline` on the training set only.
3. **Comparing 6 imbalance-aware models**:
   - Logistic Regression (`class_weight="balanced"`)
   - Random Forest (`class_weight="balanced"`)
   - XGBoost (`scale_pos_weight`)
   - Logistic Regression + SMOTE
   - Random Forest + SMOTE
   - XGBoost + SMOTE
4. **Selecting the best model by PR-AUC** (Precision-Recall Area Under Curve) and saving evaluation plots & CSV reports.
5. **Optimizing the alert threshold** by both **Maximum F1** and **Minimum Total Business Cost** (`FN * cost_missed_fraud + FP * cost_false_alarm`).
6. **Providing an interactive Streamlit dashboard** to tune thresholds live, inspect PR/ROC/Score/Cost curves, check individual UPI transactions (`Safe`, `Review`, `Block`), and review the top 50 flagged alerts.

---

## Folder Structure

```text
.
├── .streamlit/
│   └── config.toml                 # Dark theme configuration for Streamlit
├── data/
│   ├── upi_transactions.csv        # Generated 100,000 synthetic UPI rows
│   └── creditcard.csv              # (Optional) Kaggle Credit Card dataset
├── models/
│   ├── best_model.joblib           # Best model selected by PR-AUC
│   ├── scaler.joblib               # Fitted StandardScaler
│   └── training_artifacts.joblib   # Trained models & test evaluation cache
├── reports/
│   ├── model_comparison.csv        # Precision, Recall, F1, ROC-AUC, PR-AUC, CM
│   ├── threshold_analysis.csv      # Metrics across thresholds 0.01 - 0.99
│   ├── best_thresholds.json        # Optimal Max-F1 and Min-Cost thresholds
│   ├── pr_curve.png                # Precision-Recall curves
│   ├── roc_curve.png               # ROC curves
│   ├── confusion_matrix.png        # Best model confusion matrix heatmap
│   └── score_distribution.png      # Normal vs Fraud probability distribution
├── src/
│   ├── __init__.py
│   ├── config.py                   # Paths, column lists, constants, random seed
│   ├── generate_upi_data.py        # Synthetic UPI dataset generator
│   ├── preprocess.py               # Cleaning, scaling, stratified 80/20 split
│   ├── train.py                    # Trains all 6 models & saves best by PR-AUC
│   └── evaluate.py                 # Reports, charts & threshold optimization
├── app.py                          # Streamlit dark-theme dashboard
├── requirements.txt                # Python dependencies
└── README.md                       # Project documentation
```

---

## Setup & Usage

### 1. Create a Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. (Optional) Add Kaggle Credit Card Dataset
Download `creditcard.csv` from Kaggle:
- https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Place `creditcard.csv` inside the `data/` folder (`data/creditcard.csv`).  
If the file is omitted, the pipeline automatically prints a notice with the download link and falls back to the synthetic UPI dataset.

### 3. Run the ML Pipeline (Each Script Runs Standalone from Project Root)
```bash
# Step 1: Generate 100,000 synthetic UPI transactions (1% fraud)
python src/generate_upi_data.py

# Step 2: Check missing/duplicates, scale features, stratified 80/20 split
python src/preprocess.py

# Step 3: Train all 6 models and save best model (by PR-AUC) + scaler
python src/train.py

# Step 4: Evaluate all models, generate CSV/PNG reports & optimal thresholds
python src/evaluate.py
```

To run specifically on the Kaggle Credit Card dataset (if `data/creditcard.csv` is present):
```bash
python src/evaluate.py --dataset card
```

### 4. Launch the Streamlit Dashboard
```bash
streamlit run app.py
```

---

## Dashboard Screenshots (Placeholders)

> Replace the placeholders below with captures from your local Streamlit session (`streamlit run app.py`).

1. **Overview & Live Threshold Controls**  
   `![Dashboard Overview](docs/screenshots/overview_and_metrics.png)`

2. **Precision-Recall, Score Distribution & Cost Optimization Curves**  
   `![Interactive Plotly Charts](docs/screenshots/pr_and_cost_charts.png)`

3. **Live UPI Transaction Risk Scorer & Top 50 Alert Log**  
   `![Transaction Checker and Alert Log](docs/screenshots/transaction_checker_and_alerts.png)`
