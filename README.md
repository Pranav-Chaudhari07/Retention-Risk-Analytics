# CustomerGuard — Retention Risk Analytics

**CustomerGuard** is a full-stack Customer Churn Prediction and Retention Risk Analytics web application built for academic evaluation and portfolio demonstration. It combines a calibrated **Logistic Regression** machine learning pipeline, **SHAP (`LinearExplainer`)** feature attribution, a **FastAPI** backend, and a responsive **HTML5/CSS3/JavaScript** dashboard to identify at-risk telecom subscribers and support proactive retention planning.

---

## Main Features

1. **Executive Analytics Dashboard**
   - Live backend-driven KPI cards: Test Cohort Customers (`1,409`), High-Risk (`376`), Medium-Risk (`322`), Low-Risk (`711`), Model ROC-AUC (`0.8412`), and Model Accuracy (`73.88%`).
   - Interactive SVG Churn Risk Distribution donut chart with count and percentage breakdown.
   - Hold-out test-set performance metrics (`ROC-AUC`, `Accuracy`, `Precision`, `Recall`, `F1-Score`) and live 2×2 Confusion Matrix (`749 TN`, `286 FP`, `82 FN`, `292 TP`).
   - Diverging horizontal bar chart of the top 5 global Logistic Regression log-odds coefficients.
   - Historical churn rate comparisons across Contract Type, Internet Service Tier, and Payment Method.
2. **Customer Cohort Explorer**
   - Paginated, searchable, and filterable table of all `1,409` stratified hold-out test customers (`Risk Tier`, `Contract`, `Internet Service`, and `Customer ID` search).
   - Customer Detail Modal showing risk score, account profile, and retention action plan.
   - Full filtered CSV export protected against spreadsheet formula injection.
3. **Single Customer Risk Assessor & SHAP Explainability**
   - Real-time churn probability scoring for individual customer profiles (19 input attributes) with built-in High-, Medium-, and Low-Risk benchmark presets.
   - Visual risk indicator bar, independent **Risk Category** (`Low` `< 40%`, `Medium` `40–70%`, `High` `>= 70%`), and binary **Predicted Class** (`0.50` threshold: `Churn (Class 1)` vs. `Retained (Class 0)`).
   - Diverging horizontal SHAP contribution chart (Class 1 log-odds) with plain-English directional explanations and suggested retention actions.
4. **What-If Churn Risk Simulator**
   - Load any existing test-cohort customer (read-only) and modify 6 key attributes (`Contract`, `InternetService`, `PaymentMethod`, `PaperlessBilling`, `MonthlyCharges`, `tenure`) to compare original vs. hypothetical probability, risk tier, and predicted class in percentage points (`pp`) without altering the original record.
5. **Batch CSV Scoring & Export**
   - Upload IBM Telco-compatible `.csv` files (up to `5,000` rows / `10 MB`) with row-level schema, numeric range, and categorical validation.
   - Paginated (`25` rows/page) and filterable batch results table with summary KPIs (`Processed`, `High`, `Medium`, `Low`, `Average Churn Risk`).
   - Full CSV export preserving all original columns plus `churn_probability`, `risk_level`, and `predicted_class`, with spreadsheet formula-injection protection.
6. **Methodology, Privacy & Terms Views**
   - Comparative benchmark table (`Logistic Regression`, `Random Forest`, `XGBoost`), preprocessing specifications, and local in-memory privacy/governance notices.

---

## Technology Stack

- **Backend:** Python 3.12+, FastAPI, Uvicorn, Pydantic
- **Machine Learning & Explainability:** scikit-learn, SHAP (`LinearExplainer`), XGBoost (benchmark), pandas, NumPy, joblib
- **Frontend:** Vanilla HTML5, CSS3 (responsive Navy/Teal design system with mobile hamburger navigation), ES6 JavaScript, inline SVG visualizations

---

## System Architecture

```text
+---------------------------------------------------------------+
|                Frontend SPA (static/)                         |
|  index.html | style.css | script.js (8 hash-routed views)     |
+------------------------------+--------------------------------+
                               | HTTP / JSON / Multipart CSV
                               v
+---------------------------------------------------------------+
|                  FastAPI Backend (app.py)                     |
|  - CORS (trusted local/configured origins)                    |
|  - Pydantic input validation & row-level CSV validation       |
|  - In-memory cached IBM Telco stats & 1,409-row test cohort   |
+------------------------------+--------------------------------+
                               |
                               v
+---------------------------------------------------------------+
|           Serialized ML Artifacts (best_model.pkl)            |
|  - LogisticRegression (class_weight="balanced", 30 features)  |
|  - StandardScaler                                             |
|  - 100-sample SHAP LinearExplainer background                 |
+---------------------------------------------------------------+
```

---

## Machine Learning Model Information

- **Production Algorithm:** `LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")`
- **Feature Vector (`30` features):**
  - `3` scaled continuous variables (`tenure`, `MonthlyCharges`, `TotalCharges`) via `StandardScaler`
  - `5` deterministically encoded binary variables (`gender`, `Partner`, `Dependents`, `PhoneService`, `PaperlessBilling`)
  - `1` numeric binary indicator (`SeniorCitizen`)
  - `21` one-hot encoded indicator columns (`drop_first=True`) across 10 multi-class categorical attributes
- **Explainability:** `shap.LinearExplainer` initialized once at startup using a 100-sample scaled training background (`shap_background`), explaining **Class 1 (Churn)** in log-odds space.
- **Hold-Out Test Evaluation (`20%` stratified split, `N = 1,409`):**

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Logistic Regression (Balanced)** | **73.88%** | **50.52%** | **78.07%** | **61.34%** | **0.8412** | **Selected Production Model** |
| Random Forest (200 Trees) | 76.86% | 55.53% | 64.44% | 59.65% | 0.8257 | Benchmark |
| XGBoost (200 Estimators) | 75.30% | 53.04% | 60.70% | 56.61% | 0.8072 | Benchmark |

---

## Dataset Description

- **Source:** IBM Telco Customer Churn dataset (`Telecom_customer_churn.csv`)
- **Size:** `7,043` customer records (`5,634` training / `1,409` hold-out test, `80/20` stratified split)
- **Baseline Churn Rate:** `26.54%` (`1,869` churned, `5,174` retained)
- **Missing Value Handling:** `11` accounts with `tenure = 0` have blank `TotalCharges` strings; these are safely coerced to numeric and imputed during preprocessing.

---

## Installation Instructions

### Prerequisites
- **Python 3.12+** installed on your system.

### 1. Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Run Instructions

Start the FastAPI server from the project root directory:

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

Then open your browser and navigate to:

- **Web Application:** [http://127.0.0.1:8000](http://127.0.0.1:8000)
- **Interactive API Docs (Swagger UI):** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## CSV Upload Requirements & Supported Schema

CustomerGuard's Batch Scoring module supports **IBM Telco-compatible CSV files** (not arbitrary schemas):

- **File Format:** `.csv` only
- **Limits:** Maximum `5,000` rows and `10 MB` file size per upload
- **Optional Column:** `customerID` (auto-generated as `BATCH-0001`, etc., if omitted)
- **Required Columns (`19`):**
  - **Numeric:** `SeniorCitizen` (`0` or `1`), `tenure` (`0`–`120`), `MonthlyCharges` (`0`–`1000`), `TotalCharges` (`0`–`50000`; blank values imputed with cohort median)
  - **Binary (`Yes` / `No`):** `Partner`, `Dependents`, `PhoneService`, `PaperlessBilling`
  - **Gender:** `Female`, `Male`
  - **MultipleLines:** `Yes`, `No`, `No phone service`
  - **InternetService:** `DSL`, `Fiber optic`, `No`
  - **Internet Add-Ons (`OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`):** `Yes`, `No`, `No internet service`
  - **Contract:** `Month-to-month`, `One year`, `Two year`
  - **PaymentMethod:** `Electronic check`, `Mailed check`, `Bank transfer (automatic)`, `Credit card (automatic)`

A ready-to-use sample CSV template is available via `GET /api/sample-csv` or the **Download Template CSV** button in the Batch Scoring view.

---

## API Endpoint Summary

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the CustomerGuard Single-Page Application |
| `GET` | `/api/dataset-stats` | Historical dataset statistics, segment churn rates, and test-cohort risk distribution |
| `GET` | `/api/model-info` | Model metadata, test-set metrics, confusion matrix, model comparison, and coefficients |
| `GET` | `/api/test-cohort` | Paginated and filterable (`risk_level`, `contract`, `internet_service`, `search`) test cohort |
| `GET` | `/api/test-cohort/{customer_id}` | Read-only 19-attribute profile and original prediction for a single test-cohort customer |
| `POST` | `/predict` | Single-customer churn probability, risk level, predicted class, SHAP values, and suggestions |
| `POST` | `/api/batch-predict` | Validates and scores an uploaded IBM Telco-compatible CSV file |
| `GET` | `/api/sample-csv` | Downloads `customerguard_sample_dataset.csv` template |

---

## Project Limitations

- **Session-Only Batch Results:** Batch scoring results are stored ephemerally in browser memory for the active session; there is no persistent database.
- **IBM Telco-Compatible Schema Only:** Uploaded CSVs must conform to the 19-attribute IBM Telco schema.
- **Exact Categorical-Value Validation:** Categorical fields in uploaded CSVs are validated case-sensitively against the exact supported IBM Telco category strings (e.g., `"Month-to-month"`, `"Fiber optic"`).
- **Decision-Support Scope:** Predicted churn probabilities, SHAP attributions, and What-If scenarios reflect statistical patterns learned by the linear model and should be treated as decision-support guidance rather than causal proof or guaranteed retention outcomes.

