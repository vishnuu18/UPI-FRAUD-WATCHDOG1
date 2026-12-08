# Handwritten-Style Study Notes: UPI / Card Fraud Watchdog

> **Project Title:** UPI / Card Fraud Watchdog – High-Imbalance Alert System  
> **Goal:** Catch rare fraud (~1% of transactions) while letting the bank/operator tune an alert threshold slider to balance **missed fraud (FN)** against **false alarms (FP)**.

---

## 1. The Big Picture (Understand It in 2 Minutes)

Imagine a UPI payment app processing **100,000 transactions** a day, out of which only **1,000 (1%)** are fraudulent and **99,000 (99%)** are genuine.

### Why is fraud detection hard? (The Accuracy Paradox)
Suppose you build a "dumb" model that says **"Every transaction is Safe (0)"** without even looking at the data:
- Out of 100,000 transactions, it gets 99,000 right → **99.0% Accuracy!**
- Yet it caught **0 out of 1,000 frauds** → **0% useful** in the real world!

**Key Lesson:** In imbalanced datasets (~1% positive class), **Accuracy is a lie**. Instead, we care about:
1. **How many frauds we catch (Recall)**
2. **How many alerts are actually fraud (Precision)**
3. **What each mistake costs in rupees (Business Cost)**

---

## 2. Core Concepts Used (Simple Explanations)

### Concept 1: Realistic Feature Engineering (Synthetic UPI + Kaggle Fallback)
Real fraud isn't purely random — fraudsters leave behavioral clues, though normal users sometimes overlap (e.g., genuine late-night shopping or travel):
- `amount`: Transaction amount (₹). Fraud tends to be larger, though some fraudsters test small probe amounts.
- `hour`: Hour of day (`0–23`). Fraud happens more often late at night (`0–5 AM`), with daytime overlap.
- `is_new_payee`: `1` if sending money to a brand-new recipient.
- `device_changed`: `1` if logged in from a newly changed phone/device.
- `location_jump_km`: Distance from previous transaction location (e.g., sudden `200+ km` jump).
- `txns_last_1hr`: Burst velocity (multiple rapid transfers in 1 hour).
- `amount_vs_avg`: Ratio of current amount to the user's normal average spend.

We also support the real **Kaggle Credit Card Fraud dataset** (`data/creditcard.csv` with PCA features `V1–V28`, `Time`, `Amount`, `Class`). If `creditcard.csv` is missing, the code prints the Kaggle download link and falls back to the synthetic UPI dataset.

---

### Concept 2: Stratified 80/20 Train-Test Split
If you split data randomly without stratification, the test set might accidentally get `0.8%` or `1.3%` fraud.  
**Stratified split** (`stratify=y`) locks the exact fraud percentage (`1.00%`) in both sets:
- **Training set (80%):** `80,000` transactions (`800` fraud, `79,200` normal)
- **Test set (20%):** `20,000` transactions (`200` fraud, `19,800` normal)

---

### Concept 3: Feature Scaling (`StandardScaler`) & Zero Data Leakage
Features have very different scales: `amount` can be `₹50,000`, while `is_new_payee` is `0` or `1`.  
`StandardScaler` transforms every feature to mean `0` and standard deviation `1`:

$$z = \frac{x - \mu_{\text{train}}}{\sigma_{\text{train}}}$$

> **Golden Rule (No Data Leakage):**  
> We call `.fit_transform()` **ONLY on `X_train`**, and `.transform()` on `X_test`. The test set is treated like unseen future transactions — we never let its mean or std leak into training!

---

### Concept 4: Two Ways to Handle Class Imbalance (99:1)

#### Method A: Class Weighting / Cost-Sensitive Learning
Instead of changing the data, we tell the model: *"Paying attention to 1 missed fraud is ~99× more important than 1 normal transaction."*
- **Logistic Regression & Random Forest:** `class_weight="balanced"`
- **XGBoost:** `scale_pos_weight = n_negative / n_positive` ($\approx 79,200 / 800 = 99$)

#### Method B: SMOTE (Synthetic Minority Over-sampling Technique)
Instead of duplicating existing fraud rows (which causes overfitting), **SMOTE** picks a fraud point, looks at its nearest fraud neighbors, and creates **new synthetic fraud points** along the line segments connecting them until classes are balanced (`50/50`).

> **Critical Rule — SMOTE ONLY on Training Data:**  
> If you run SMOTE before splitting, synthetic fraud rows created from test-set neighbors leak into training, inflating scores falsely!  
> We use `imblearn.pipeline.Pipeline([("smote", SMOTE()), ("classifier", model)])`:
> - During `.fit(X_train, y_train)` → SMOTE oversamples **training data only**.
> - During `.predict_proba(X_test)` → SMOTE is **automatically skipped**, so the test set stays untouched at `1%` fraud!

---

### Concept 5: The 3 Machine Learning Algorithms Compared

1. **Logistic Regression (Linear Baseline):**  
   Draws a straight weighted boundary combining features into a probability (0 to 1) using the sigmoid function. Fast and interpretable, but struggles with complex non-linear combinations (e.g., *high amount + new payee + night hour together*).
2. **Random Forest (Bagging of Decision Trees):**  
   Builds `150` independent decision trees on random subsets of data/features and averages their votes. Captures non-linear rules well without overfitting easily.
3. **XGBoost (Gradient Boosted Trees):**  
   Builds `200` shallow trees **sequentially** — each new tree focuses specifically on fixing the mistakes made by previous trees. With `eval_metric="aucpr"` and `scale_pos_weight`, it excels on imbalanced tabular data.

---

### Concept 6: Evaluation Metrics for Imbalanced Fraud Data

From the **Confusion Matrix**:
- **TP (True Positive):** Fraud caught! *(Good)*
- **FN (False Negative):** Fraud missed! *(Very expensive)*
- **FP (False Positive):** Genuine transaction flagged as fraud *(False alarm / customer annoyance)*
- **TN (True Negative):** Genuine transaction passed safely *(Good)*

Key formulas:
- **Precision** (When we raise an alarm, how often is it truly fraud?):
  $$\text{Precision} = \frac{TP}{TP + FP}$$
- **Recall** (Out of all real frauds, how many did we catch?):
  $$\text{Recall} = \frac{TP}{TP + FN}$$
- **F1 Score** (Harmonic mean balancing Precision & Recall):
  $$F_1 = \frac{2 \times \text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$
- **ROC-AUC vs PR-AUC:**  
  ROC-AUC uses False Positive Rate ($FP / (FP + TN)$). Because $TN$ is huge (`19,800`), even `1,000` false alarms only give a small FPR, making ROC-AUC look optimistically high (`0.97+`) for all models.  
  **PR-AUC (Precision-Recall AUC)** ignores $TN$ and focuses purely on the minority fraud class — making **PR-AUC the gold standard metric** for choosing the best fraud model!

---

### Concept 7: Threshold Tuning & Business Cost Optimization

Every model outputs a **probability score** between `0.00` and `1.00` (not just 0 or 1).  
By default, ML libraries cut at `0.50`, but in fraud detection `0.50` is rarely optimal!

We sweep thresholds $t \in \{0.01, 0.02, \dots, 0.99\}$:
- **Lowering $t$ (e.g., `0.05`):** Catches almost all fraud (high Recall, low FN), but triggers more false alarms (higher FP).
- **Raising $t$ (e.g., `0.91`):** Very few false alarms (high Precision), but misses stealthier frauds (higher FN).

We compute total rupee cost at every threshold:
$$\text{Total Cost} = (\text{FN} \times \text{Cost}_{\text{missed fraud}}) + (\text{FP} \times \text{Cost}_{\text{false alarm}})$$

With defaults `₹10,000` per missed fraud and `₹50` per false alarm (`200:1` ratio), missing 1 fraud costs as much as `200` false alarms — so the cost-optimal threshold shifts low!

---

### Concept 8: 3-Zone Risk Decision (`Safe` / `Review` / `Block`)
In the live UPI transaction checker (`app.py`), instead of a harsh binary yes/no, we convert probability into a **0–100 Risk Score** and define a buffer band around the threshold $t$:
- **Safe:** Clearly below threshold → Approve transaction smoothly.
- **Review:** Inside the boundary zone near $t$ → Ask for extra OTP / biometric / manual review.
- **Block:** Well above threshold → Block transaction immediately.

---

## 3. How We Built This Project (Step-by-Step Pipeline)

```mermaid
flowchart LR
    A["1. Data Generation<br/>src/generate_upi_data.py<br/>100,000 txns (1% fraud)"] --> B["2. Preprocessing<br/>src/preprocess.py<br/>Clean + 80/20 Stratified Split<br/>+ StandardScaler (train only)"]
    B --> C["3. Training<br/>src/train.py<br/>3 Weighted + 3 SMOTE Pipelines<br/>Select Best by PR-AUC"]
    C --> D["4. Evaluation<br/>src/evaluate.py<br/>Metrics CSV + 4 PNG Charts<br/>Max-F1 & Min-Cost Thresholds"]
    D --> E["5. Dashboard<br/>app.py (Streamlit)<br/>Live Slider + Plotly Charts<br/>UPI Scorer + Top-50 Alert Log"]
```

1. **Step 1 — `src/config.py`:** Centralized all paths (`data/`, `models/`, `reports/`), column lists, `RANDOM_SEED = 42`, and default costs (`10000` / `50`) so nothing is hardcoded across scripts.
2. **Step 2 — `src/generate_upi_data.py`:** Built a synthetic generator using `np.random.default_rng(42)` creating `99,000` normal and `1,000` fraud rows with intentional overlap (e.g., 25% of fraud uses small probe amounts; 5% of normal transactions are high-value) so models cannot cheat.
3. **Step 3 — `src/preprocess.py`:** Built `load_dataset()` supporting both synthetic UPI and Kaggle `creditcard.csv` (with automatic fallback + Kaggle link), checked nulls/duplicates, applied stratified 80/20 split, fit `StandardScaler` only on `X_train`, and saved `models/scaler.joblib`.
4. **Step 4 — `src/train.py`:** Trained all 6 models (`LogisticRegression`, `RandomForestClassifier`, `XGBClassifier` — each in weighted and `ImbPipeline`+`SMOTE` forms), ranked them by test **PR-AUC**, and saved the winner (`models/best_model.joblib`).
5. **Step 5 — `src/evaluate.py`:** Computed Precision, Recall, F1, ROC-AUC, PR-AUC, and Confusion Matrices; exported `reports/model_comparison.csv`, `reports/threshold_analysis.csv`, `reports/best_thresholds.json`, and 4 matplotlib/seaborn charts (`pr_curve.png`, `roc_curve.png`, `confusion_matrix.png`, `score_distribution.png`).
6. **Step 6 — `app.py`:** Built a dark-theme Streamlit app (`.streamlit/config.toml`) with cached model loading, interactive Plotly charts, a `"Use suggested threshold"` button synced cleanly via `st.session_state`, a live UPI transaction form, and the Top-50 Alert Log.

---

## 4. Actual Results Observed on Our Run (`20,000` Test Rows, `200` Frauds)

| Model | Precision (@0.5) | Recall (@0.5) | F1 (@0.5) | ROC-AUC | PR-AUC | TP / FP / FN |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **XGBoost (Weighted)** *(Winner)* | 0.5042 | 0.8950 | 0.6450 | 0.9894 | **0.8714** | 179 / 176 / 21 |
| **XGBoost + SMOTE** | 0.5455 | 0.9000 | 0.6792 | 0.9893 | 0.8675 | 180 / 150 / 20 |
| **Random Forest (Weighted)** | 0.7678 | 0.8100 | 0.7883 | 0.9853 | 0.8536 | 162 / 49 / 38 |
| **Random Forest + SMOTE** | 0.5833 | 0.8400 | 0.6885 | 0.9863 | 0.8226 | 168 / 120 / 32 |
| **Logistic Regression + SMOTE** | 0.1412 | 0.9200 | 0.2448 | 0.9769 | 0.7909 | 184 / 1119 / 16 |
| **Logistic Regression (Weighted)** | 0.1397 | 0.9200 | 0.2426 | 0.9770 | 0.7904 | 184 / 1133 / 16 |

### Threshold Optimization on Best Model (`XGBoost (Weighted)`)
- **Max-F1 Threshold (`0.91`):** `F1 = 0.8135`, `Precision = 0.8441`, `Recall = 0.7850`, `Cost = ₹431,450`
- **Min-Cost Threshold (`0.05`):** `Cost = ₹136,100` (`TP = 193`, `FN = 7`, `FP = 1,322`, `Recall = 0.9650`)

**What this proves:** Even though `0.91` gives the highest F1 score, `0.05` saves nearly **₹3,00,000** in total business cost because catching 36 extra frauds (`FN` drops from 43 to 7) far outweighs the cost of extra false alarms!

---

## 5. Quick Viva / Exam Q&A

1. **Q: Why didn't you use Accuracy to pick the best model?**  
   *A:* With 1% fraud, predicting "0" for everything gives 99% accuracy while catching zero frauds. PR-AUC focuses directly on Precision and Recall of the rare fraud class.
2. **Q: Why is PR-AUC better than ROC-AUC here?**  
   *A:* ROC-AUC depends on False Positive Rate ($FP / (FP + TN)$), which gets diluted when True Negatives ($TN = 19,800$) are huge. PR-AUC uses Precision ($TP / (TP + FP)$), immediately exposing false-alarm explosions.
3. **Q: Why did you put SMOTE inside `imblearn.pipeline.Pipeline` instead of running `SMOTE().fit_resample(X, y)` at the start?**  
   *A:* Running SMOTE before train-test split leaks synthetic test patterns into training. `ImbPipeline` ensures SMOTE runs **only** on `X_train` during `.fit()` and never touches `X_test`.
4. **Q: Why did `StandardScaler` fit only on `X_train`?**  
   *A:* To prevent data leakage from the test distribution into training feature scaling.
5. **Q: Why do weighted XGBoost and SMOTE give different results?**  
   *A:* Class weighting penalizes minority errors in the loss function without inventing data; SMOTE generates interpolated synthetic samples in feature space. Tree-based XGBoost with `scale_pos_weight` slightly outperformed SMOTE here (`0.8714` vs `0.8675` PR-AUC).
6. **Q: Why is the Min-Cost threshold (`0.05`) much lower than the Max-F1 threshold (`0.91`)?**  
   *A:* Because a missed fraud costs `₹10,000` while a false alarm costs only `₹50` (a `200:1` asymmetry). The optimizer prefers extra verification alerts over letting expensive fraud slip through.
