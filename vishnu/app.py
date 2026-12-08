"""
Streamlit Dark-Theme Dashboard for:
UPI / Card Fraud Watchdog – High-Imbalance Alert System

Run from project root:
    streamlit run app.py
"""

from pathlib import Path
import sys
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
import streamlit as st

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DEFAULT_COST_FALSE_ALARM,
    DEFAULT_COST_MISSED_FRAUD,
    KAGGLE_CARD_DATA_PATH,
    KAGGLE_DOWNLOAD_URL,
    MODELS_DIR,
    UPI_FEATURE_COLUMNS,
)
from src.evaluate import analyze_thresholds, compute_threshold_metrics
from src.train import train_all_models


# ----------------------------------------------------------------------
# Page Config & Dark Theme Styling
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="UPI / Card Fraud Watchdog",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .stApp {
            background-color: #0E1117;
            color: #FAFAFA;
        }
        div[data-testid="stMetric"] {
            background-color: #161B22;
            border: 1px solid #262C36;
            padding: 12px 16px;
            border-radius: 10px;
        }
        .status-badge {
            padding: 10px 16px;
            border-radius: 8px;
            font-weight: 600;
            font-size: 1.05rem;
            text-align: center;
            margin-top: 8px;
        }
        .badge-safe {
            background-color: rgba(0, 212, 170, 0.15);
            border: 1px solid #00D4AA;
            color: #00D4AA;
        }
        .badge-review {
            background-color: rgba(255, 209, 102, 0.15);
            border: 1px solid #FFD166;
            color: #FFD166;
        }
        .badge-block {
            background-color: rgba(255, 75, 75, 0.15);
            border: 1px solid #FF4B4B;
            color: #FF4B4B;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------
# Cached Artifact Loaders
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading trained fraud detection models...")
def load_dataset_artifacts(dataset_choice: str) -> Tuple[Dict[str, Any], bool]:
    """
    Load training artifacts for the requested dataset ('upi' or 'card').
    If 'card' is requested and data/creditcard.csv is missing, return a flag
    and fall back to the synthetic UPI artifacts.
    """
    fallback_triggered = False
    target_choice = dataset_choice

    if dataset_choice == "card" and not KAGGLE_CARD_DATA_PATH.exists():
        fallback_triggered = True
        target_choice = "upi"

    ds_artifacts_path = MODELS_DIR / f"{target_choice}_training_artifacts.joblib"
    default_artifacts_path = MODELS_DIR / "training_artifacts.joblib"

    if ds_artifacts_path.exists():
        artifacts = joblib.load(ds_artifacts_path)
    elif target_choice == "upi" and default_artifacts_path.exists():
        artifacts = joblib.load(default_artifacts_path)
    else:
        artifacts = train_all_models(dataset_choice=target_choice)

    return artifacts, fallback_triggered


@st.cache_resource(show_spinner=False)
def load_upi_inference_assets() -> Tuple[Any, Any, str]:
    """Load the best UPI model and scaler for the live transaction checker."""
    upi_artifacts_path = MODELS_DIR / "upi_training_artifacts.joblib"
    default_artifacts_path = MODELS_DIR / "training_artifacts.joblib"

    if upi_artifacts_path.exists():
        art = joblib.load(upi_artifacts_path)
    elif default_artifacts_path.exists():
        art = joblib.load(default_artifacts_path)
    else:
        art = train_all_models(dataset_choice="upi")

    return art["best_model"], art["scaler"], art["best_model_name"]


@st.cache_data(show_spinner=False)
def build_model_comparison_table(_artifacts: Dict[str, Any]) -> pd.DataFrame:
    """Compute evaluation metrics at threshold 0.50 + ROC-AUC & PR-AUC for all models."""
    y_test = _artifacts["y_test"]
    probs_dict = _artifacts["test_probabilities"]
    rows = []

    for model_name, y_prob in probs_dict.items():
        m = compute_threshold_metrics(y_test, y_prob, threshold=0.50)
        roc_auc = float(roc_auc_score(y_test, y_prob))
        pr_auc = float(average_precision_score(y_test, y_prob))
        rows.append(
            {
                "Model": model_name,
                "PR-AUC": round(pr_auc, 4),
                "ROC-AUC": round(roc_auc, 4),
                "Precision (@0.5)": round(m["precision"], 4),
                "Recall (@0.5)": round(m["recall"], 4),
                "F1 (@0.5)": round(m["f1"], 4),
                "TP": m["tp"],
                "FP": m["fp"],
                "FN": m["fn"],
                "TN": m["tn"],
            }
        )

    return pd.DataFrame(rows).sort_values("PR-AUC", ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------------
# Handle Pending Threshold Updates Before Rendering Sidebar Slider
# ----------------------------------------------------------------------
if "threshold_slider" not in st.session_state:
    st.session_state["threshold_slider"] = 0.50

if "pending_threshold" in st.session_state:
    st.session_state["threshold_slider"] = float(st.session_state.pop("pending_threshold"))


# ----------------------------------------------------------------------
# Sidebar Controls
# ----------------------------------------------------------------------
st.sidebar.title("🛡️ Watchdog Controls")

dataset_option = st.sidebar.radio(
    "Select Dataset",
    options=["UPI Synthetic", "Kaggle Credit Card"],
    index=0,
)
dataset_choice = "upi" if dataset_option == "UPI Synthetic" else "card"

artifacts, fallback_triggered = load_dataset_artifacts(dataset_choice)
meta = artifacts["meta"]
overview = artifacts["overview"]
y_test = artifacts["y_test"]
test_probabilities = artifacts["test_probabilities"]
best_model_name = artifacts["best_model_name"]
X_test_raw = artifacts["X_test_raw"]
test_ids = artifacts["test_ids"]

if fallback_triggered:
    st.sidebar.warning(
        f"`data/creditcard.csv` was not found. Falling back to **UPI Synthetic** data.\n\n"
        f"[Download Kaggle Credit Card Dataset]({KAGGLE_DOWNLOAD_URL})"
    )

model_names = list(test_probabilities.keys())
default_model_idx = model_names.index(best_model_name)
selected_model_name = st.sidebar.selectbox(
    "Active Scoring Model",
    options=model_names,
    index=default_model_idx,
    help="Defaults to the best model selected by PR-AUC.",
)

threshold = st.sidebar.slider(
    "Alert Threshold",
    min_value=0.01,
    max_value=0.99,
    step=0.01,
    key="threshold_slider",
    help="Transactions with fraud probability >= threshold trigger an alert.",
)

st.sidebar.markdown("---")
st.sidebar.subheader("Business Cost Settings")
cost_missed_fraud = st.sidebar.number_input(
    "Cost of Missed Fraud (FN)",
    min_value=0.0,
    value=float(DEFAULT_COST_MISSED_FRAUD),
    step=500.0,
)
cost_false_alarm = st.sidebar.number_input(
    "Cost of False Alarm (FP)",
    min_value=0.0,
    value=float(DEFAULT_COST_FALSE_ALARM),
    step=10.0,
)


# ----------------------------------------------------------------------
# Header & Fallback Notice
# ----------------------------------------------------------------------
st.title("🛡️ UPI / Card Fraud Watchdog – High-Imbalance Alert System")
st.caption(
    f"Active Dataset: **{meta['dataset_label']}** | "
    f"Active Model: **{selected_model_name}** | "
    f"Best by PR-AUC: **{best_model_name}**"
)

if fallback_triggered:
    st.info(
        f"**Kaggle dataset missing (`data/creditcard.csv`).** "
        f"Download it from [Kaggle Credit Card Fraud Detection]({KAGGLE_DOWNLOAD_URL}) "
        f"and place `creditcard.csv` inside `data/`. Currently displaying the **UPI Synthetic** fallback dataset."
    )


# ----------------------------------------------------------------------
# Section 1: Dataset Overview & Class Imbalance
# ----------------------------------------------------------------------
st.subheader("1. Dataset Overview & Class Imbalance")

ov_col1, ov_col2, ov_col3, ov_col4 = st.columns([1, 1, 1, 1.6])
with ov_col1:
    st.metric("Total Transactions", f"{overview['total_transactions']:,}")
with ov_col2:
    st.metric("Fraud Count", f"{overview['fraud_count']:,}")
with ov_col3:
    st.metric("Fraud Rate (%)", f"{overview['fraud_pct']:.2f}%")
with ov_col4:
    imbalance_df = pd.DataFrame(
        {
            "Class": ["Normal (0)", "Fraud (1)"],
            "Count": [overview["normal_count"], overview["fraud_count"]],
        }
    )
    fig_imb = px.bar(
        imbalance_df,
        x="Class",
        y="Count",
        color="Class",
        text="Count",
        color_discrete_map={"Normal (0)": "#00D4AA", "Fraud (1)": "#FF4B4B"},
        template="plotly_dark",
        height=200,
    )
    fig_imb.update_traces(texttemplate="%{text:,}", textposition="outside")
    fig_imb.update_layout(
        showlegend=False,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="#161B22",
        plot_bgcolor="#161B22",
        yaxis_title=None,
        xaxis_title=None,
    )
    st.plotly_chart(fig_imb, width="stretch")


# ----------------------------------------------------------------------
# Section 2: Live Threshold Metrics & Confusion Matrix
# ----------------------------------------------------------------------
y_prob_active = test_probabilities[selected_model_name]
live = compute_threshold_metrics(
    y_test,
    y_prob_active,
    threshold=threshold,
    cost_missed_fraud=cost_missed_fraud,
    cost_false_alarm=cost_false_alarm,
)

st.subheader(f"2. Live Alert Performance (Threshold = {threshold:.2f})")

m1, m2, m3, m4, m5, m6, m7 = st.columns(7)
m1.metric("Fraud Caught (TP)", f"{live['tp']:,}")
m2.metric("Fraud Missed (FN)", f"{live['fn']:,}")
m3.metric("False Alarms (FP)", f"{live['fp']:,}")
m4.metric("Precision", f"{live['precision']:.3f}")
m5.metric("Recall", f"{live['recall']:.3f}")
m6.metric("F1 Score", f"{live['f1']:.3f}")
m7.metric("Total Cost", f"₹{live['total_cost']:,.0f}")

# Confusion Matrix + PR Curve side-by-side
cm_col, pr_col = st.columns(2)

with cm_col:
    cm_matrix = [[live["tn"], live["fp"]], [live["fn"], live["tp"]]]
    cm_text = [
        [f"TN: {live['tn']:,}", f"FP: {live['fp']:,}"],
        [f"FN: {live['fn']:,}", f"TP: {live['tp']:,}"],
    ]
    fig_cm = go.Figure(
        data=go.Heatmap(
            z=cm_matrix,
            x=["Predicted Normal", "Predicted Fraud"],
            y=["Actual Normal", "Actual Fraud"],
            text=cm_text,
            texttemplate="%{text}",
            textfont={"size": 15},
            colorscale=[[0, "#161B22"], [0.5, "#1E5F74"], [1, "#00D4AA"]],
            showscale=False,
        )
    )
    fig_cm.update_layout(
        title=f"Confusion Matrix (Threshold = {threshold:.2f})",
        template="plotly_dark",
        paper_bgcolor="#161B22",
        plot_bgcolor="#161B22",
        height=380,
        yaxis=dict(autorange="reversed"),
    )
    st.plotly_chart(fig_cm, width="stretch")

with pr_col:
    prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_prob_active)
    pr_auc_val = average_precision_score(y_test, y_prob_active)

    fig_pr = go.Figure()
    fig_pr.add_trace(
        go.Scatter(
            x=rec_curve,
            y=prec_curve,
            mode="lines",
            name=f"PR Curve (AUC={pr_auc_val:.4f})",
            line=dict(color="#00D4AA", width=2.5),
        )
    )
    fig_pr.add_trace(
        go.Scatter(
            x=[live["recall"]],
            y=[live["precision"]],
            mode="markers+text",
            name=f"Current Threshold ({threshold:.2f})",
            marker=dict(color="#FF4B4B", size=14, symbol="star"),
            text=[f"T={threshold:.2f}"],
            textposition="top right",
        )
    )
    fig_pr.update_layout(
        title="Precision-Recall Curve with Current Threshold",
        xaxis_title="Recall",
        yaxis_title="Precision",
        xaxis=dict(range=[0, 1.02]),
        yaxis=dict(range=[0, 1.05]),
        template="plotly_dark",
        paper_bgcolor="#161B22",
        plot_bgcolor="#161B22",
        height=380,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_pr, width="stretch")


# ----------------------------------------------------------------------
# Section 3: Score Distribution & Cost vs Threshold Optimization
# ----------------------------------------------------------------------
st.subheader("3. Risk Score Distribution & Threshold Cost Optimization")
dist_col, cost_col = st.columns(2)

with dist_col:
    normal_scores = y_prob_active[y_test == 0]
    fraud_scores = y_prob_active[y_test == 1]

    fig_dist = go.Figure()
    fig_dist.add_trace(
        go.Histogram(
            x=normal_scores,
            nbinsx=45,
            histnorm="probability density",
            name="Normal (0)",
            marker_color="#00D4AA",
            opacity=0.60,
        )
    )
    fig_dist.add_trace(
        go.Histogram(
            x=fraud_scores,
            nbinsx=45,
            histnorm="probability density",
            name="Fraud (1)",
            marker_color="#FF4B4B",
            opacity=0.65,
        )
    )
    fig_dist.add_vline(
        x=threshold,
        line_width=2.5,
        line_dash="dash",
        line_color="#FFD166",
        annotation_text=f"Threshold = {threshold:.2f}",
        annotation_position="top right",
    )
    fig_dist.update_layout(
        title="Score Distribution: Normal vs Fraud",
        xaxis_title="Predicted Fraud Probability",
        yaxis_title="Density",
        barmode="overlay",
        template="plotly_dark",
        paper_bgcolor="#161B22",
        plot_bgcolor="#161B22",
        height=400,
    )
    st.plotly_chart(fig_dist, width="stretch")

with cost_col:
    sweep_df, best_f1_row, min_cost_row = analyze_thresholds(
        y_test,
        y_prob_active,
        cost_missed_fraud=cost_missed_fraud,
        cost_false_alarm=cost_false_alarm,
    )
    suggested_threshold = float(min_cost_row["threshold"])

    fig_cost = go.Figure()
    fig_cost.add_trace(
        go.Scatter(
            x=sweep_df["threshold"],
            y=sweep_df["total_cost"],
            mode="lines",
            name="Total Cost",
            line=dict(color="#4EA8DE", width=2.5),
        )
    )
    fig_cost.add_trace(
        go.Scatter(
            x=[suggested_threshold],
            y=[min_cost_row["total_cost"]],
            mode="markers+text",
            name=f"Cheapest (T={suggested_threshold:.2f})",
            marker=dict(color="#00D4AA", size=14, symbol="diamond"),
            text=[f"Min: ₹{min_cost_row['total_cost']:,.0f} @ {suggested_threshold:.2f}"],
            textposition="top center",
        )
    )
    fig_cost.add_vline(
        x=threshold,
        line_width=2,
        line_dash="dot",
        line_color="#FFD166",
    )
    fig_cost.update_layout(
        title="Total Business Cost vs Alert Threshold",
        xaxis_title="Threshold",
        yaxis_title="Total Cost (₹)",
        template="plotly_dark",
        paper_bgcolor="#161B22",
        plot_bgcolor="#161B22",
        height=350,
    )
    st.plotly_chart(fig_cost, width="stretch")

    opt_c1, opt_c2 = st.columns([2, 1])
    with opt_c1:
        st.caption(
            f"Cheapest threshold: **{suggested_threshold:.2f}** "
            f"(Cost: **₹{min_cost_row['total_cost']:,.0f}**) | "
            f"Max-F1 threshold: **{best_f1_row['threshold']:.2f}** "
            f"(F1: **{best_f1_row['f1']:.3f}**)"
        )
    with opt_c2:
        if st.button("Use suggested threshold", type="primary", width="stretch"):
            st.session_state["pending_threshold"] = suggested_threshold
            st.rerun()


# ----------------------------------------------------------------------
# Section 4: Model Comparison Table
# ----------------------------------------------------------------------
st.subheader("4. Model Comparison Table (Test Set)")
comparison_df = build_model_comparison_table(artifacts)
st.dataframe(
    comparison_df,
    width="stretch",
    hide_index=True,
)


# ----------------------------------------------------------------------
# Section 5: Check a Transaction (UPI Model)
# ----------------------------------------------------------------------
st.subheader("5. Check a Transaction (Live UPI Risk Scorer)")
upi_model, upi_scaler, upi_model_name = load_upi_inference_assets()

with st.form("check_upi_transaction"):
    f_col1, f_col2, f_col3, f_col4 = st.columns(4)
    with f_col1:
        inp_amount = st.number_input("Amount (₹)", min_value=1.0, max_value=200000.0, value=4500.0, step=100.0)
        inp_hour = st.slider("Hour of Day (0–23)", min_value=0, max_value=23, value=2)
    with f_col2:
        inp_new_payee = st.selectbox("Is New Payee?", options=[0, 1], index=1, format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
        inp_device_changed = st.selectbox("Device Changed?", options=[0, 1], index=0, format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
    with f_col3:
        inp_loc_jump = st.number_input("Location Jump (km)", min_value=0.0, max_value=3000.0, value=120.0, step=10.0)
        inp_txns_1hr = st.number_input("Transactions in Last 1 Hr", min_value=1, max_value=50, value=4, step=1)
    with f_col4:
        inp_amt_vs_avg = st.number_input("Amount vs User Average (x)", min_value=0.1, max_value=30.0, value=3.5, step=0.1)
        st.write("")
        submitted = st.form_submit_button("Analyze Transaction Risk", type="primary", width="stretch")

if submitted:
    input_df = pd.DataFrame(
        [
            {
                "amount": inp_amount,
                "hour": inp_hour,
                "is_new_payee": inp_new_payee,
                "device_changed": inp_device_changed,
                "location_jump_km": inp_loc_jump,
                "txns_last_1hr": inp_txns_1hr,
                "amount_vs_avg": inp_amt_vs_avg,
            }
        ],
        columns=UPI_FEATURE_COLUMNS,
    )
    scaled_input = upi_scaler.transform(input_df)
    prob = float(upi_model.predict_proba(scaled_input)[0, 1])
    risk_score = prob * 100.0

    # Symmetric review zone around current threshold
    low_band = min(0.08, threshold * 0.40)
    high_band = min(0.08, (1.0 - threshold) * 0.40)
    safe_cutoff = max(0.0, threshold - low_band)
    block_cutoff = min(1.0, threshold + high_band)

    if prob < safe_cutoff:
        decision = "Safe"
        badge_class = "badge-safe"
        desc = "Below alert threshold — low fraud risk."
    elif prob <= block_cutoff:
        decision = "Review"
        badge_class = "badge-review"
        desc = "Near alert threshold — trigger step-up OTP / manual review."
    else:
        decision = "Block"
        badge_class = "badge-block"
        desc = "Well above alert threshold — high fraud risk, block immediately."

    res_col1, res_col2 = st.columns([1, 2])
    with res_col1:
        st.metric("UPI Risk Score (0–100)", f"{risk_score:.1f} / 100")
    with res_col2:
        st.markdown(
            f'<div class="status-badge {badge_class}">Decision: {decision} — {desc}</div>',
            unsafe_allow_html=True,
        )
    st.caption(
        f"Scored by `{upi_model_name}` | Threshold = `{threshold:.2f}` "
        f"(Safe < `{safe_cutoff*100:.1f}`, Review `{safe_cutoff*100:.1f}`–`{block_cutoff*100:.1f}`, "
        f"Block > `{block_cutoff*100:.1f}`)"
    )


# ----------------------------------------------------------------------
# Section 6: Alert Log (Top 50 Flagged Test Transactions)
# ----------------------------------------------------------------------
st.subheader(f"6. Alert Log — Top 50 Flagged Test Transactions (Score >= {threshold*100:.0f})")

alert_df = X_test_raw.copy()
alert_df.insert(0, "txn_id", test_ids)
alert_df["risk_score"] = np.round(y_prob_active * 100.0, 2)
alert_df["actual_label"] = np.where(y_test == 1, "Fraud", "Normal")

flagged_df = (
    alert_df[y_prob_active >= threshold]
    .sort_values(by="risk_score", ascending=False)
    .head(50)
    .reset_index(drop=True)
)

total_flagged = int((y_prob_active >= threshold).sum())
st.caption(f"Showing top {len(flagged_df)} of {total_flagged:,} flagged transactions at threshold {threshold:.2f}.")
st.dataframe(flagged_df, width="stretch", hide_index=True)
