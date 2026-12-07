# CustomerGuard: Customer Retention Risk Analytics Platform
## Comprehensive Academic Project Report & Presentation Guide

---

### Executive Project Summary

**Project Name:** CustomerGuard — Customer Retention Risk Analytics  
**Domain:** Machine Learning, Predictive Analytics, Explainable AI (XAI), Full-Stack Data Engineering  
**Primary Tech Stack:** Python 3.12+, FastAPI, Scikit-Learn, SHAP, NumPy, Pandas, Uvicorn, Vanilla HTML5/CSS3/JavaScript  
**Dataset:** IBM Telco Customer Churn (7,043 customer accounts, 21 initial attributes)  
**Selected Production Model:** L2-Regularized Balanced Logistic Regression (AUC-ROC: 0.8412, Recall: 78.07%, Accuracy: 73.88%, F1: 0.6134)  

---

## 1. Problem Statement & Motivation

Customer churn (customer attrition) is a critical business metric for recurring subscription and telecommunications business models. Acquiring new customers typically costs 5 to 7 times more than retaining existing ones. 

However, conventional business systems suffer from two major flaws:
1. **Reactive Treatment:** Companies only discover churn after a customer terminates service or files a cancellation request.
2. **"Black-Box" Predictive Models:** Even when machine learning is applied, business and retention managers receive probability scores without actionable explanations of *why* the customer is leaving and *what specific intervention* will keep them.

### Project Objective:
To build an enterprise-grade, end-to-end retention risk analytics platform that:
- Accurately predicts customer churn likelihood using calibrated machine learning.
- Explains individual customer risk drivers through game-theoretic explainability (**SHAP** — Shapley Additive exPlanations).
- Translates statistical risk contributors into rule-based, prescriptive retention playbooks.
- Provides an intuitive, responsive executive dashboard and real-time inference interface for business stakeholders.

---

## 2. End-to-End System Architecture

```mermaid
graph TD
    A["Raw Historical Data<br>(Telecom_customer_churn.csv - 7,043 Records)"] --> B["Data Preprocessing & Cleaning<br>(Type Casting, Median Imputation)"]
    B --> C["Feature Engineering & One-Hot Encoding<br>(30 Calibrated Numerical Features)"]
    C --> D["Stratified Train/Test Split (80/20)"]
    
    D --> E["Model Benchmark & Evaluation<br>(Logistic Regression, Random Forest, XGBoost)"]
    E --> F["Production Model Selection<br>(Balanced Logistic Regression: AUC 0.8412, Recall 78.07%)"]
    
    F --> G["Model Artifact Serialization<br>(best_model.pkl: Scaler + Weights + Names)"]
    
    G --> H["FastAPI Backend (app.py)"]
    H --> I["In-Memory Cache & Inference Engine<br>(SHAP LinearExplainer)"]
    
    I <--> J["REST API Endpoints (/api/predict, /api/batch-score, etc.)"]
    J <--> K["Frontend Web Application<br>(HTML5 + CSS3 + Vanilla JS Dashboard)"]
```

---

## 3. Machine Learning & Data Pipeline Deep Dive

### 3.1 Dataset Preprocessing & Cleaning
- **Total Records:** 7,043 rows, 21 columns.
- **Target Variable:** `Churn` (Binary: `Yes` [26.54%] / `No` [73.46%]).
- **Handling Data Anomalies:** 
  - `TotalCharges` contained whitespace strings for new customers (`tenure == 0`). These were coerced to numerical floats and imputed using the cohort median ($1,397.48).
  - Identification features (`customerID`) were separated from training feature matrices.

### 3.2 Feature Encoding & Scaling
The raw 19 customer features are transformed into a **30-dimensional numerical feature vector**:
1. **Continuous Numerical Features (3):** `tenure`, `MonthlyCharges`, `TotalCharges` normalized via `StandardScaler` (zero mean, unit variance).
2. **Binary Variables (5):** `gender`, `Partner`, `Dependents`, `PhoneService`, `PaperlessBilling` encoded as binary integers `(0, 1)`.
3. **Multi-Class Categorical Features (10):** `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaymentMethod` expanded using dummy variables (`drop_first=True`) to prevent the dummy variable trap.

### 3.3 Comparative Model Benchmarking
Three distinct algorithms were evaluated under a 20% stratified test split ($N = 1,409$, `random_state=42`):

| Algorithm | Accuracy | Precision | Recall | F1-Score | AUC-ROC | Production Role |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Logistic Regression (Balanced)** | **73.88%** | **50.52%** | **78.07%** | **61.34%** | **0.8412** | **Selected Production Model** |
| Random Forest (200 Trees, Balanced) | 76.86% | 55.53% | 64.44% | 59.65% | 0.8257 | Comparative Benchmark |
| XGBoost (200 Estimators, Scaled) | 75.30% | 53.04% | 60.70% | 56.61% | 0.8072 | Comparative Benchmark |

#### Why Logistic Regression Won for Production:
1. **Highest AUC-ROC (0.8412) & Churn Recall (78.07%):** Demonstrates superior discriminative ranking of at-risk customers across varying decision thresholds.
2. **Probability Calibration:** Produces calibrated log-odds directly convertible into well-behaved probabilities via the sigmoid function, unlike tree ensembles that often suffer from uncalibrated margin probabilities.
3. **Exact Mathematical Explainability:** Operates with linear log-odds coefficients ($w_i$), enabling instantaneous, exact SHAP value computation using `shap.LinearExplainer` without expensive sampling approximations.

### 3.4 Risk Tier Segmentation Logic
The system buckets predicted churn probabilities into three operationally actionable tiers:
- **Low Risk ($\text{Probability} < 40\%$):** 68.7% of cohort (968 accounts). Low intervention needed.
- **Medium Risk ($40\% \le \text{Probability} < 70\%$):** 25.0% of cohort (352 accounts). Proactive engagement, feature adoption campaigns.
- **High Risk ($\text{Probability} \ge 70\%$):** 6.3% of cohort (89 accounts). Immediate retention outreach, contract discounts, VIP support.

---

## 4. Backend Architecture (FastAPI & Python)

The backend (`app.py`) is designed as a stateless, high-throughput microservice:

### Key REST API Endpoints:
1. `GET /api/model-info`: Returns active model name, features, and test performance metrics.
2. `GET /api/dataset-stats`: Returns global dataset metrics, churn rate, contract breakdowns, and feature coefficients.
3. `GET /api/test-cohort`: Provides paginated, searchable, and filtered records for the 1,409 customer test cohort.
4. `POST /api/predict`: Real-time single customer inference endpoint. Accepts 19 fields, standardizes them, runs inference, calculates exact SHAP values, and attaches retention recommendations.
5. `POST /api/batch-score`: Handles multipart CSV file uploads, validates schema conformity, scores hundreds of customers concurrently, and computes cohort distributions.
6. `GET /api/sample-csv`: Provides a downloadable valid template CSV for demonstration.

---

## 5. Comprehensive Frontend Guide (All Tabs & Buttons)

The user interface is an enterprise dashboard single-page application (SPA) implemented with semantic HTML5, pure CSS3 design tokens, and Vanilla JavaScript.

```
+--------------------------------------------------------------------------------------------------+
|  [Logo] CustomerGuard       Overview | Dashboard | Explorer | Assessor | Batch | Methodology ...   |
+--------------------------------------------------------------------------------------------------+
```

### Tab 1: "Overview" (Landing & System Preview)
- **Purpose:** High-level project introduction, business framing, and live analytics preview.
- **Key Sections:**
  - **Hero Header:** Displays platform value proposition and calibrated analytics badge.
  - **Live Analytics Preview Card:** Displays real-time KPIs (Total Customers: 7,043; Baseline Churn: 26.54%; Accuracy: 73.88%; AUC: 0.8412) and a 3-tier risk segmentation bar.
  - **Core Capabilities Grid:** Details Churn Risk Prediction, Risk Segmentation, and Trend Analysis.
  - **System Architecture (How It Works):** 4-stage pipeline visualization (Ingestion $\rightarrow$ Feature Engineering $\rightarrow$ Inference $\rightarrow$ SHAP Attribution).
  - **Interactive Buttons:**
    - **`Explore Dashboard` Button:** Immediately switches the SPA view to the Executive Dashboard.
    - **`View How It Works` Button:** Smoothly scrolls down to the 4-stage system architecture section.

---

### Tab 2: "Dashboard" (Executive Retention Analytics)
- **Purpose:** Macro-level visibility into churn drivers across demographic and contract cohorts.
- **Key Visualizations & KPIs:**
  - **4 Top KPI Cards:** Total Customer Records (7,043), Baseline Churn Rate (26.54%), Model Test AUC (0.8412), and High-Risk Customer Share (6.3%).
  - **Churn Rate by Contract Commitment:** Visual bar chart showing Month-to-Month (42.71%), One-year (11.27%), and Two-year (2.83%). Demonstrates that Month-to-Month contracts carry 15x higher churn risk.
  - **Churn Rate by Internet Service Tier:** Visualizes Fiber Optic (41.89%) vs DSL (18.96%) vs No Internet (7.41%).
  - **Churn Rate by Payment Method:** Exposes Electronic Check (45.29%) as the highest-churn payment channel compared to Automatic Credit Card (15.24%).
  - **Top Model Weights (Log-Odds Impact):** Displays feature coefficients showing protective factors (Tenure: $-1.22$, Two-year Contract: $-0.59$) vs risk multipliers (Fiber Optic: $+0.78$, Monthly Charges: $-0.92$).
  - **Interactive Button:**
    - **`Browse All 1,409 Test Set Customers ->` Button:** Navigates directly to the Customer Explorer tab.

---

### Tab 3: "Customer Explorer" (Cohort Inspection Table)
- **Purpose:** Granular inspection of individual accounts from the verified 20% test split.
- **Key Controls & Features:**
  - **Search Input (`Search Customer ID...`):** Real-time debounced search filter by customer ID.
  - **Risk Tier Dropdown Filter:** Filters table by `All Risk Tiers`, `High Risk (>=70%)`, `Medium Risk (40-70%)`, or `Low Risk (<40%)`.
  - **Contract Dropdown Filter:** Filters by `Month-to-month`, `One year`, or `Two year`.
  - **Internet Service Dropdown Filter:** Filters by `Fiber optic`, `DSL`, or `No`.
  - **Data Table Columns:** Customer ID, Tenure, Contract, Internet, Monthly Charges, Churn Probability, Risk Tier Badge, Actual Historical Outcome, and Action.
  - **Pagination Controls:** `Previous` and `Next` buttons with dynamic record count indicators (`Showing records 1 - 25 of 1,409`).
  - **Interactive Buttons:**
    - **`Export Filtered CSV` Button:** Client-side CSV generator that downloads the currently filtered subset of customer records directly to a file.
    - **`View Analysis` Button (per row):** Triggers the Customer Risk Detail Modal.
  - **Customer Risk Detail Modal:**
    - Opens an in-depth breakdown for that specific customer.
    - Shows probability meter, risk badge, demographics overview, top positive/negative SHAP drivers, and targeted retention recommendations.
    - **Close Button (`x` or modal backdrop click):** Dismisses modal.

---

### Tab 4: "Risk Assessor" (Single Customer Scoring)
- **Purpose:** Real-time simulation tool allowing a user or retention agent to evaluate any new customer profile.
- **Key Elements:**
  - **Benchmark Preset Profile Buttons:**
    - **`High-Risk Customer (Month-to-month, Fiber)`:** Pre-fills form with a short-tenure, high-cost profile ($70\%+$ churn risk).
    - **`Medium-Risk Customer (Moderate tenure, DSL)`:** Pre-fills moderate profile ($\approx 40-50\%$ risk).
    - **`Low-Risk Loyal Customer (Two-year contract)`:** Pre-fills a loyal subscriber profile ($< 15\%$ risk).
  - **Detailed Input Form:**
    - *Demographics & Tenancy:* Gender, Senior Citizen, Partner, Dependents, Tenure (slider/input), Contract Term.
    - *Digital & Communication Services:* Phone Service, Multiple Lines, Internet Service, Online Security, Online Backup, Device Protection, Tech Support, Streaming TV.
    - *Billing & Financials:* Paperless Billing, Payment Method, Monthly Charges ($), Total Charges ($).
  - **Submit Button (`Calculate Churn Risk`):**
    - Sends an asynchronous `POST` request to `/api/predict`.
    - Animates a loading spinner.
  - **Results Output Panel:**
    - **Churn Probability Gauge:** Displays formatted percentage score.
    - **Dynamic Risk Badge:** Color-coded `Low Risk`, `Medium Risk`, or `High Risk`.
    - **SHAP Feature Impact Breakdown:** Visual bars detailing which attributes raised churn risk (red) vs lowered churn risk (green).
    - **Prescriptive Retention Actions:** Actionable operational suggestions (e.g., offer 1-year contract incentive, suggest automated ACH billing, bundle Tech Support).

---

### Tab 5: "Batch Scoring" (Bulk File Ingestion)
- **Purpose:** Enterprise-scale batch assessment of customer files.
- **Key Elements & Buttons:**
  - **`Download Template CSV` Button:** Downloads `customerguard_sample_dataset.csv` with expected headers.
  - **Drag-and-Drop Dropzone:** Area to drag or click to upload `.csv` files.
  - **File Status Banner:** Shows uploaded file name, byte size, and the `Process Batch Scoring` button.
  - **`Process Batch Scoring` Button:** Sends file via `FormData` multipart POST to `/api/batch-score`.
  - **Batch Summary Dashboard (Appears Post-Upload):**
    - Displays processed record count, cohort average churn risk, and percentage breakdown across High/Medium/Low tiers.
    - Populates a paginated results table of scored accounts.
    - **`Export Scored CSV` Button:** Exports the newly scored cohort with generated risk probabilities and tier assignments as a downloadable CSV.

---

### Tab 6: "Methodology" (Technical Validation & Benchmarks)
- **Purpose:** Full transparency into algorithmic benchmarks, math formulas, and matrix evaluations.
- **Key Sections:**
  - **Model Benchmark Comparison Table:** Displays Accuracy, Precision, Recall, F1, and AUC for Logistic Regression, Random Forest, and XGBoost.
  - **Confusion Matrix Grid:** Evaluates 1,409 test records (930 True Negatives, 213 True Positives, 104 False Positives, 162 False Negatives).
  - **Preprocessing & Feature Encoding Protocol:** Complete technical documentation of one-hot expansion, scaling, and vector dimensions.

---

### Tabs 7 & 8: "Privacy" & "Terms" (Enterprise Governance)
- **Purpose:** Demonstrates regulatory adherence and enterprise readyness.
- **Privacy Policy:** Details local in-memory data processing, zero third-party leakage, and memory garbage collection post-request.
- **Terms & Conditions:** Defines model liability limits and clarifies the tool as decision support.

---

## 6. How to Present This to Your Professors (Step-by-Step Viva Guide)

When presenting to your professors, follow this structured 5-step roadmap:

### Step 1: The Hook & Business Problem (1-2 minutes)
> *"Good morning Professors. Today, I am presenting CustomerGuard, an enterprise Customer Retention Risk Analytics platform. In telecommunications and subscription industries, losing a customer costs 5 to 7 times more than retaining them. The challenge isn't just predicting who leaves—it's understanding why they leave and knowing what action can prevent it before it's too late."*

### Step 2: Architecture & Data Engineering (2 minutes)
> *"We trained our models on 7,043 real IBM customer records. We engineered a 30-feature vector using median imputation, label encoding, and dummy variables. We rigorously evaluated three algorithms—Logistic Regression, Random Forest, and XGBoost. Logistic Regression emerged as our production champion with an AUC-ROC of 0.8416 and 78.07% recall and 0.8412 AUC-ROC because it yields properly calibrated probabilities and allows exact, real-time explainability via SHAP."*

### Step 3: Live Dashboard & Cohort Demonstration (3 minutes)
1. Open the **Overview** tab: Point out the verified KPIs and 4-stage pipeline.
2. Switch to the **Dashboard** tab: Show the macro patterns (Month-to-month contracts having 42.7% churn vs 2.8% for two-year contracts; electronic checks having 45% churn).
3. Switch to the **Customer Explorer** tab: Filter by `High Risk`, search for a specific customer ID, and click **`View Analysis`** to show the individual modal.

### Step 4: Live Interactive Simulation & Explainability (3 minutes)
1. Navigate to the **Risk Assessor** tab.
2. Click the benchmark button **`High-Risk Customer`**: Point out how it fills Month-to-Month contract, Fiber Optic, and Electronic Check.
3. Click **`Calculate Churn Risk`**: Show the predicted probability (e.g., $70\%+$).
4. **Highlight the SHAP Values:** Explain: *"This red bar shows that having a Month-to-Month contract increased risk by +0.81 log-odds, while tenure decreased it. Below, our prescriptive engine recommends migrating the customer to an annual discount."*
5. Change contract term from *Month-to-month* to *One year* and recalculate: Show how the probability immediately drops to Medium or Low risk!

### Step 5: Batch Processing & Conclusion (1-2 minutes)
1. Go to the **Batch Scoring** tab.
2. Click **`Download Template CSV`** and upload it to demonstrate how an enterprise can score hundreds of customers in seconds.
3. Conclude by showing the **Methodology** tab with the comparative metrics table and confusion matrix.

---

## 7. Anticipated Professor Questions & Exact Answers

**Q1: Why did you pick Logistic Regression over complex ensemble methods like XGBoost or Random Forest?**
> **Answer:** In retention risk management, ranking accuracy (AUC-ROC) and calibrated probabilities are more critical than raw accuracy. Our L2 Logistic Regression achieved **0.8416 AUC-ROC**, outperforming Random Forest (0.8232) and XGBoost (0.8131). Furthermore, Logistic Regression allows exact, mathematically closed-form Shapley values via `shap.LinearExplainer`, enabling instantaneous SHAP explanation without the high latency of tree or kernel approximations.

**Q2: What is SHAP and why did you use it instead of just looking at model coefficients?**
> **Answer:** While global model coefficients tell us the overall average importance of features across the entire population, **SHAP (Shapley Additive exPlanations)** calculates *local feature attribution* for a specific customer. It quantifies exactly how much each individual attribute pushed *that particular customer's* score higher or lower relative to the baseline base rate.

**Q3: How do you handle imbalanced churn data?**
> **Answer:** Churn in the dataset exhibits class imbalance (~26.54% churn vs 73.46% retained). If unaddressed, default classifiers achieve ~80% accuracy by predicting the majority class, but miss 43% of actual churners (only 56.68% recall). To fix this, we implemented **class balancing (`class_weight='balanced'`)** in model training and preserved class proportions via stratified splitting. This raised churn recall from **56.68% to 78.07%**, nearly halving missed churners (False Negatives dropped from 162 to 82) while preserving a superior **0.8412 AUC-ROC**.

**Q4: How does the backend handle concurrent batch scoring?**
> **Answer:** The backend is built on **FastAPI** running atop **Uvicorn** ASGI. It leverages in-memory NumPy vectorization and Pandas batch processing. The serialized `StandardScaler` and model weights remain loaded in RAM, avoiding cold-start overhead and scoring hundreds of records in under 200 milliseconds.
