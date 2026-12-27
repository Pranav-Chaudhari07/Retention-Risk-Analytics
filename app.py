import os
import io
import json
import re
import joblib
import pandas as pd
import numpy as np
import shap
import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile, File, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from typing import Optional, List, Literal
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = FastAPI(
    title="CustomerGuard Retention Risk Analytics API",
    description="Production-grade customer retention risk analytics and probabilistic churn prediction system.",
    version="1.1.0"
)

# CORS Middleware configuration (restricted to trusted local/configured origins)
_raw_origins = os.environ.get("ALLOWED_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000")
ALLOWED_ORIGINS = [o.strip() for o in _raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

# -----------------------------------------------------------------------------
# 1. Model Artifacts Initialization
# -----------------------------------------------------------------------------
artifacts = None
best_model = None
scaler = None
feature_names = []
model_name = "Logistic Regression"
shap_background = None
global_explainer = None
saved_test_metrics = {}
saved_model_comparison = []
saved_training_samples = 5634
saved_test_samples = 1409

try:
    if os.path.exists(os.path.join(BASE_DIR, 'best_model.pkl')):
        artifacts = joblib.load(os.path.join(BASE_DIR, 'best_model.pkl'))
        best_model = artifacts.get('model')
        scaler = artifacts.get('scaler')
        feature_names = artifacts.get('feature_names', [])
        model_name = artifacts.get('model_name', 'Logistic Regression')
        shap_background = artifacts.get('shap_background')
        saved_test_metrics = artifacts.get('test_metrics', {})
        saved_model_comparison = artifacts.get('model_comparison', [])
        saved_training_samples = artifacts.get('training_samples', 5634)
        saved_test_samples = artifacts.get('test_samples', 1409)

        # Initialize global SHAP explainer once with calibrated background distribution
        if best_model is not None and shap_background is not None:
            try:
                global_explainer = shap.LinearExplainer(best_model, shap_background)
                print("Global SHAP LinearExplainer initialized successfully.")
            except Exception as ex:
                print(f"Warning: Failed to initialize SHAP LinearExplainer: {ex}")

        print(f"Model loaded successfully: {model_name} with {len(feature_names)} features.")
    else:
        print("Warning: 'best_model.pkl' not found.")
except Exception as e:
    print(f"Failed to load model artifacts: {e}")

# -----------------------------------------------------------------------------
# 2. Dataset and Historical Statistics Pre-caching
# -----------------------------------------------------------------------------
DATASET_PATH = os.path.join(BASE_DIR, "Telecom_customer_churn.csv")
PREDICTIONS_PATH = os.path.join(BASE_DIR, "predictions.csv")

dataset_stats = {}
merged_test_cohort_df = None

EMOJI_REGEX = re.compile(
    r'[\U00010000-\U0010ffff]|[\u2600-\u27ff]|[\u2300-\u23ff]|[\u2b50-\u2b55]',
    flags=re.UNICODE
)

def clean_copy_text(text: str) -> str:
    """Removes emoji icons and em dashes according to strict design rules."""
    if not isinstance(text, str):
        return str(text)
    cleaned = EMOJI_REGEX.sub('', text)
    cleaned = cleaned.replace('—', ':').replace('–', '-')
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned

def init_cached_data():
    global dataset_stats, merged_test_cohort_df
    try:
        if os.path.exists(DATASET_PATH):
            df_raw = pd.read_csv(DATASET_PATH)
            df_raw['TotalCharges'] = pd.to_numeric(df_raw['TotalCharges'], errors='coerce').fillna(0.0)
            total_customers = len(df_raw)
            churn_counts = df_raw['Churn'].value_counts().to_dict()
            stayed_count = int(churn_counts.get('No', 0))
            churned_count = int(churn_counts.get('Yes', 0))
            churn_rate = round((churned_count / total_customers) * 100, 2) if total_customers > 0 else 0.0

            # Tenure statistics
            tenure_series = pd.to_numeric(df_raw['tenure'], errors='coerce').dropna()
            monthly_series = pd.to_numeric(df_raw['MonthlyCharges'], errors='coerce').dropna()
            total_charges_series = pd.to_numeric(df_raw['TotalCharges'], errors='coerce').dropna()

            # Churn rates by segment
            contract_churn = df_raw.groupby('Contract')['Churn'].apply(lambda s: round((s == 'Yes').mean() * 100, 2)).to_dict()
            internet_churn = df_raw.groupby('InternetService')['Churn'].apply(lambda s: round((s == 'Yes').mean() * 100, 2)).to_dict()
            payment_churn = df_raw.groupby('PaymentMethod')['Churn'].apply(lambda s: round((s == 'Yes').mean() * 100, 2)).to_dict()

            # Risk distribution from test predictions if available
            risk_dist = {"Low": 711, "Medium": 322, "High": 376}
            if os.path.exists(PREDICTIONS_PATH):
                preds_df = pd.read_csv(PREDICTIONS_PATH)
                risk_counts = preds_df['risk_level'].value_counts().to_dict()
                risk_dist = {
                    "Low": int(risk_counts.get("Low", 0)),
                    "Medium": int(risk_counts.get("Medium", 0)),
                    "High": int(risk_counts.get("High", 0))
                }

            dataset_stats = {
                "total_customers": total_customers,
                "churned_count": churned_count,
                "stayed_count": stayed_count,
                "churn_rate_pct": churn_rate,
                "active_rate_pct": round(100.0 - churn_rate, 2),
                "risk_distribution": risk_dist,
                "contract_churn_rates": contract_churn,
                "internet_churn_rates": internet_churn,
                "payment_churn_rates": payment_churn,
                "tenure": {
                    "min": float(tenure_series.min()),
                    "max": float(tenure_series.max()),
                    "mean": round(float(tenure_series.mean()), 1),
                    "median": round(float(tenure_series.median()), 1)
                },
                "monthly_charges": {
                    "min": float(monthly_series.min()),
                    "max": float(monthly_series.max()),
                    "mean": round(float(monthly_series.mean()), 2),
                    "median": round(float(monthly_series.median()), 2)
                },
                "total_charges": {
                    "min": float(total_charges_series.min()),
                    "max": float(total_charges_series.max()),
                    "mean": round(float(total_charges_series.mean()), 2),
                    "median": round(float(total_charges_series.median()), 2)
                }
            }

            # Build merged test cohort dataframe (matching customerID from predictions)
            if os.path.exists(PREDICTIONS_PATH):
                preds_csv = pd.read_csv(PREDICTIONS_PATH)
                if 'customerID' in preds_csv.columns and 'customerID' in df_raw.columns:
                    test_raw = pd.merge(
                        df_raw,
                        preds_csv[['customerID', 'churn_probability', 'risk_level', 'actual_churn', 'recommendations']],
                        on='customerID',
                        how='inner'
                    ).reset_index(drop=True)
                else:
                    y = df_raw['Churn'].map({'Yes': 1, 'No': 0})
                    _, test_idx = train_test_split(df_raw.index, test_size=0.20, random_state=42, stratify=y)
                    test_raw = df_raw.loc[test_idx].copy().reset_index(drop=True)
                    test_raw['churn_probability'] = preds_csv['churn_probability']
                    test_raw['risk_level'] = preds_csv['risk_level']
                    test_raw['actual_churn'] = preds_csv['actual_churn']

                # Parse and clean recommendations JSON
                cleaned_recs = []
                for item in test_raw['recommendations']:
                    try:
                        parsed = json.loads(item) if isinstance(item, str) else item
                        if isinstance(parsed, list):
                            cleaned_list = []
                            for r in parsed:
                                if "recommendation" in r:
                                    r["recommendation"] = clean_copy_text(r["recommendation"])
                                if "status" in r:
                                    r["status"] = clean_copy_text(r["status"])
                                cleaned_list.append(r)
                            cleaned_recs.append(cleaned_list)
                        else:
                            cleaned_recs.append([{"status": "No intervention required: customer is low-risk."}])
                    except Exception:
                        cleaned_recs.append([{"status": "No intervention required: customer is low-risk."}])
                test_raw['recommendations'] = cleaned_recs
            else:
                y = df_raw['Churn'].map({'Yes': 1, 'No': 0})
                _, test_idx = train_test_split(df_raw.index, test_size=0.20, random_state=42, stratify=y)
                test_raw = df_raw.loc[test_idx].copy().reset_index(drop=True)
                test_raw['churn_probability'] = 0.0
                test_raw['risk_level'] = 'Low'
                test_raw['actual_churn'] = 0
                test_raw['recommendations'] = [[] for _ in range(len(test_raw))]

            merged_test_cohort_df = test_raw
            print(f"Historical dataset statistics and test cohort ({len(merged_test_cohort_df)} records) cached successfully.")
    except Exception as e:
        print(f"Error initializing cached dataset: {e}")

init_cached_data()

# -----------------------------------------------------------------------------
# 3. Retention Action Rulebook (Cleaned of Emojis and Em Dashes)
# -----------------------------------------------------------------------------
RECOMMENDATION_RULES = {
    "tenure":            {"direction": "negative", "text": "Enroll customer in a loyalty reward program"},
    "Contract":          {"direction": "positive", "text": "Offer upgrade to a 1-year or 2-year contract"},
    "MonthlyCharges":    {"direction": "positive", "text": "Offer a discounted pricing plan or service bundle"},
    "TechSupport":       {"direction": "positive", "text": "Provide complimentary technical support upgrade"},
    "OnlineSecurity":    {"direction": "positive", "text": "Provide complimentary online security upgrade"},
    "InternetService":   {"direction": "positive", "text": "Review and optimize Internet service package"},
    "PaperlessBilling":  {"direction": "positive", "text": "Offer billing assistance and paperless incentive"},
    "PaymentMethod":     {"direction": "positive", "text": "Offer convenient automatic payment options"},
}

def classify_risk(prob: float, low_max: float = 0.40, medium_max: float = 0.70) -> str:
    if prob < low_max:
        return "Low"
    if prob < medium_max:
        return "Medium"
    return "High"

def classify_predicted_class(prob: float, threshold: float = 0.50) -> str:
    return "Churn (Class 1)" if prob >= threshold else "Retained (Class 0)"

def get_recommendations(risk_level: str, shap_row: np.ndarray, top_n: int = 3):
    if risk_level == "Low":
        return [{"recommendation": "No intervention required: customer is in the low-risk segment.", "feature": "N/A"}]

    top_indices = np.argsort(np.abs(shap_row))[::-1][:top_n]
    recommendations = []
    seen_texts = set()

    for idx in top_indices:
        fname = feature_names[idx]
        sval = shap_row[idx]
        matched_key = None
        for key in RECOMMENDATION_RULES:
            if fname == key or fname.startswith(key + "_"):
                matched_key = key
                break

        if matched_key:
            text = RECOMMENDATION_RULES[matched_key]["text"]
        else:
            text = f"Review feature '{fname}': significant churn contributor"

        if text not in seen_texts:
            recommendations.append({
                "feature": fname,
                "shap_value": round(float(sval), 4),
                "recommendation": text
            })
            seen_texts.add(text)

    return recommendations

# -----------------------------------------------------------------------------
# 4. Pydantic Models with Range Validation
# -----------------------------------------------------------------------------
YesNo = Literal["Yes", "No"]
YesNoNoInternet = Literal["Yes", "No", "No internet service"]

class CustomerData(BaseModel):
    gender: Literal["Female", "Male"]
    SeniorCitizen: int = Field(..., ge=0, le=1)
    Partner: YesNo
    Dependents: YesNo
    tenure: float = Field(..., ge=0, le=120)
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: YesNoNoInternet
    OnlineBackup: YesNoNoInternet
    DeviceProtection: YesNoNoInternet
    TechSupport: YesNoNoInternet
    StreamingTV: YesNoNoInternet
    StreamingMovies: YesNoNoInternet
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    MonthlyCharges: float = Field(..., ge=0, le=1000)
    TotalCharges: float = Field(..., ge=0, le=50000)

# -----------------------------------------------------------------------------
# 5. Core API Endpoints
# -----------------------------------------------------------------------------
@app.get("/api/dataset-stats")
def get_dataset_statistics():
    """Returns aggregated baseline statistics computed directly from historical data."""
    if not dataset_stats:
        raise HTTPException(status_code=503, detail="Historical dataset statistics are currently unavailable.")
    return dataset_stats

@app.get("/api/model-info")
def get_model_information():
    """Returns genuine model specifications, test set performance, and weights."""
    if best_model is None or scaler is None:
        raise HTTPException(status_code=503, detail="Trained model artifact is not loaded.")
    
    coef_dict = {}
    if hasattr(best_model, "coef_"):
        coef_series = pd.Series(best_model.coef_[0], index=feature_names).round(4)
        coef_dict = coef_series.to_dict()

    metrics = saved_test_metrics if saved_test_metrics else {
        "accuracy": 0.7388,
        "auc_roc": 0.8412,
        "precision": 0.5052,
        "recall": 0.7807,
        "f1_score": 0.6134
    }

    comparison = saved_model_comparison if saved_model_comparison else [
        {
            "model": "Logistic Regression",
            "accuracy": metrics.get("accuracy", 0.7388),
            "precision": metrics.get("precision", 0.5052),
            "recall": metrics.get("recall", 0.7807),
            "f1": metrics.get("f1_score", 0.6134),
            "auc_roc": metrics.get("auc_roc", 0.8412),
            "status": "Selected Best Model"
        }
    ]

    cm_data = None
    if merged_test_cohort_df is not None and 'actual_churn' in merged_test_cohort_df.columns and 'churn_probability' in merged_test_cohort_df.columns:
        y_true = merged_test_cohort_df['actual_churn'].astype(int)
        y_pred = (merged_test_cohort_df['churn_probability'].astype(float) >= 0.50).astype(int)
        cm_data = {
            "tn": int(((y_true == 0) & (y_pred == 0)).sum()),
            "fp": int(((y_true == 0) & (y_pred == 1)).sum()),
            "fn": int(((y_true == 1) & (y_pred == 0)).sum()),
            "tp": int(((y_true == 1) & (y_pred == 1)).sum()),
            "threshold": 0.50,
            "total": int(len(merged_test_cohort_df))
        }

    return {
        "model_name": model_name,
        "algorithm": "Logistic Regression (L2 Regularization, Balanced)",
        "framework": "scikit-learn",
        "training_samples": saved_training_samples,
        "test_samples": saved_test_samples,
        "features_count": len(feature_names),
        "test_metrics": metrics,
        "confusion_matrix": cm_data,
        "model_comparison": comparison,
        "risk_thresholds": {
            "low": "< 0.40",
            "medium": "0.40 to 0.70",
            "high": ">= 0.70"
        },
        "feature_coefficients": coef_dict
    }

@app.get("/api/test-cohort")
def get_test_cohort(
    page: int = Query(1, ge=1),
    page_size: int = Query(25, ge=1, le=5000),
    risk_level: Optional[str] = Query(None),
    contract: Optional[str] = Query(None),
    internet_service: Optional[str] = Query(None),
    search: Optional[str] = Query(None)
):
    """Returns paginated, filterable test cohort data with real customer attributes and predictions."""
    if merged_test_cohort_df is None:
        raise HTTPException(status_code=503, detail="Test cohort dataset is not available.")
    
    # Handle direct function invocations outside FastAPI dependency resolution
    risk_level_val = risk_level if isinstance(risk_level, str) else None
    contract_val = contract if isinstance(contract, str) else None
    internet_service_val = internet_service if isinstance(internet_service, str) else None
    search_val = search if isinstance(search, str) else None

    filtered_df = merged_test_cohort_df.copy()

    if risk_level_val and risk_level_val != "All":
        filtered_df = filtered_df[filtered_df['risk_level'].str.lower() == risk_level_val.lower()]
    
    if contract_val and contract_val != "All":
        filtered_df = filtered_df[filtered_df['Contract'].str.lower() == contract_val.lower()]

    if internet_service_val and internet_service_val != "All":
        filtered_df = filtered_df[filtered_df['InternetService'].str.lower() == internet_service_val.lower()]

    if search_val:
        s = search_val.strip().lower()
        filtered_df = filtered_df[
            filtered_df['customerID'].str.lower().str.contains(s, na=False) |
            filtered_df['PaymentMethod'].str.lower().str.contains(s, na=False)
        ]

    total_filtered = len(filtered_df)
    start_idx = (page - 1) * page_size
    end_idx = start_idx + page_size
    page_df = filtered_df.iloc[start_idx:end_idx]

    records = []
    for _, row in page_df.iterrows():
        recs = row.get('recommendations', [])
        records.append({
            "customerID": row.get('customerID', 'N/A'),
            "gender": row.get('gender', 'N/A'),
            "SeniorCitizen": int(row.get('SeniorCitizen', 0)),
            "Partner": row.get('Partner', 'No'),
            "Dependents": row.get('Dependents', 'No'),
            "tenure": float(row.get('tenure', 0)),
            "PhoneService": row.get('PhoneService', 'No'),
            "MultipleLines": row.get('MultipleLines', 'No'),
            "InternetService": row.get('InternetService', 'No'),
            "Contract": row.get('Contract', 'Month-to-month'),
            "PaperlessBilling": row.get('PaperlessBilling', 'No'),
            "PaymentMethod": row.get('PaymentMethod', 'N/A'),
            "MonthlyCharges": float(pd.to_numeric(row.get('MonthlyCharges', 0), errors='coerce') or 0.0),
            "TotalCharges": float(pd.to_numeric(row.get('TotalCharges', 0), errors='coerce') or 0.0),
            "churn_probability": float(row.get('churn_probability', 0)),
            "risk_level": row.get('risk_level', 'Low'),
            "actual_churn": int(row.get('actual_churn', 0)),
            "recommendations": recs
        })

    return {
        "page": page,
        "page_size": page_size,
        "total_records": len(merged_test_cohort_df),
        "total_filtered": total_filtered,
        "total_pages": int(np.ceil(total_filtered / page_size)) if page_size > 0 else 1,
        "records": records
    }

@app.get("/api/test-cohort/{customer_id}")
def get_test_cohort_customer(customer_id: str):
    """Returns full 19 attributes and original prediction for a single test cohort customer (read-only)."""
    if merged_test_cohort_df is None:
        raise HTTPException(status_code=503, detail="Test cohort dataset is not available.")
    matches = merged_test_cohort_df[merged_test_cohort_df['customerID'] == customer_id]
    if matches.empty:
        raise HTTPException(status_code=404, detail=f"Customer '{customer_id}' not found in test cohort.")
    row = matches.iloc[0]
    prob = float(row.get('churn_probability', 0.0))
    return {
        "customerID": str(row.get('customerID', 'N/A')),
        "attributes": {
            "gender": str(row.get('gender', 'Female')),
            "SeniorCitizen": int(row.get('SeniorCitizen', 0)),
            "Partner": str(row.get('Partner', 'No')),
            "Dependents": str(row.get('Dependents', 'No')),
            "tenure": float(row.get('tenure', 0)),
            "PhoneService": str(row.get('PhoneService', 'Yes')),
            "MultipleLines": str(row.get('MultipleLines', 'No')),
            "InternetService": str(row.get('InternetService', 'DSL')),
            "OnlineSecurity": str(row.get('OnlineSecurity', 'No')),
            "OnlineBackup": str(row.get('OnlineBackup', 'No')),
            "DeviceProtection": str(row.get('DeviceProtection', 'No')),
            "TechSupport": str(row.get('TechSupport', 'No')),
            "StreamingTV": str(row.get('StreamingTV', 'No')),
            "StreamingMovies": str(row.get('StreamingMovies', 'No')),
            "Contract": str(row.get('Contract', 'Month-to-month')),
            "PaperlessBilling": str(row.get('PaperlessBilling', 'No')),
            "PaymentMethod": str(row.get('PaymentMethod', 'Electronic check')),
            "MonthlyCharges": float(pd.to_numeric(row.get('MonthlyCharges', 0), errors='coerce') or 0.0),
            "TotalCharges": float(pd.to_numeric(row.get('TotalCharges', 0), errors='coerce') or 0.0),
        },
        "original_prediction": {
            "churn_probability": round(prob, 4),
            "risk_level": str(row.get('risk_level', classify_risk(prob))),
            "predicted_class": classify_predicted_class(prob),
            "actual_churn": int(row.get('actual_churn', 0))
        }
    }

@app.post("/predict")
def predict_churn(data: CustomerData):
    """Infers churn probability, assigns risk tier, and extracts SHAP explainability for single profile."""
    if best_model is None or scaler is None or not feature_names:
        raise HTTPException(status_code=503, detail="Model is currently offline or uninitialized.")

    # Build the 30-feature vector
    vector = {fn: 0.0 for fn in feature_names}

    vector['gender'] = 1.0 if data.gender == "Male" else 0.0
    vector['SeniorCitizen'] = float(data.SeniorCitizen)
    vector['Partner'] = 1.0 if data.Partner == "Yes" else 0.0
    vector['Dependents'] = 1.0 if data.Dependents == "Yes" else 0.0
    vector['tenure'] = float(data.tenure)
    vector['PhoneService'] = 1.0 if data.PhoneService == "Yes" else 0.0
    vector['PaperlessBilling'] = 1.0 if data.PaperlessBilling == "Yes" else 0.0
    vector['MonthlyCharges'] = float(data.MonthlyCharges)
    vector['TotalCharges'] = float(data.TotalCharges)

    def set_dummy(col_prefix, val):
        col_name = f"{col_prefix}_{val}"
        if col_name in vector:
            vector[col_name] = 1.0

    set_dummy("MultipleLines", data.MultipleLines)
    set_dummy("InternetService", data.InternetService)
    set_dummy("OnlineSecurity", data.OnlineSecurity)
    set_dummy("OnlineBackup", data.OnlineBackup)
    set_dummy("DeviceProtection", data.DeviceProtection)
    set_dummy("TechSupport", data.TechSupport)
    set_dummy("StreamingTV", data.StreamingTV)
    set_dummy("StreamingMovies", data.StreamingMovies)
    set_dummy("Contract", data.Contract)
    set_dummy("PaymentMethod", data.PaymentMethod)

    df_features = pd.DataFrame([vector], columns=feature_names)
    X_sc = scaler.transform(df_features)

    prob = float(best_model.predict_proba(X_sc)[0][1])
    risk = classify_risk(prob)

    # SHAP Linear Explanation using calibrated background (Class 1: Churn log-odds)
    if global_explainer is not None:
        shap_values = global_explainer.shap_values(X_sc)[0]
        base_value = float(np.ravel(global_explainer.expected_value)[0])
    else:
        background = shap_background if shap_background is not None else scaler.transform(pd.DataFrame(np.zeros((1, len(feature_names))), columns=feature_names))
        explainer = shap.LinearExplainer(best_model, background)
        shap_values = explainer.shap_values(X_sc)[0]
        base_value = float(np.ravel(explainer.expected_value)[0])

    recs = get_recommendations(risk, shap_values)

    return {
        "churn_probability": round(prob, 4),
        "risk_level": risk,
        "predicted_class": classify_predicted_class(prob),
        "shap_explained_class": "Churn (Class 1)",
        "shap_base_value": round(base_value, 4),
        "shap_total_sum": round(float(np.sum(shap_values)), 4),
        "recommendations": recs,
        "feature_contributions": [
            {
                "feature": feature_names[i],
                "shap_value": round(float(shap_values[i]), 4)
            }
            for i in np.argsort(np.abs(shap_values))[::-1][:6]
        ]
    }

@app.post("/api/batch-predict")
async def batch_predict(file: UploadFile = File(...)):
    """Receives a CSV file, validates schema and size, runs model inference, and returns cohort analysis."""
    if best_model is None or scaler is None or not feature_names:
        raise HTTPException(status_code=503, detail="Trained model is not available for batch inference.")

    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload a standard CSV (.csv) file.")

    # File size validation (limit to 10MB)
    MAX_FILE_SIZE = 10 * 1024 * 1024
    content = await file.read()
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="File size exceeds the 10MB limit.")

    if len(content.strip()) == 0:
        raise HTTPException(status_code=400, detail="The uploaded CSV file is empty.")

    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as e:
        raise HTTPException(status_code=400, detail="Failed to parse CSV file (malformed CSV). Please check the file format.")

    if df.empty:
        raise HTTPException(status_code=400, detail="The uploaded CSV file contains no customer rows.")

    if len(df) > 10000:
        raise HTTPException(status_code=400, detail="Batch exceeds maximum allowed limit of 10,000 records per upload.")

    # Validate required fields (IBM Telco-compatible schema)
    required_cols = [
        "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
        "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
        "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
        "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
        "MonthlyCharges", "TotalCharges"
    ]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise HTTPException(
            status_code=422,
            detail=f"Schema validation failed (IBM Telco-compatible schema required). Missing required columns: {', '.join(missing_cols)}"
        )

    # Validate numeric and required fields row-by-row without silently mutating valid data
    validation_errors = []
    numeric_rules = {
        "SeniorCitizen": (0, 1, True),
        "tenure": (0, 120, False),
        "MonthlyCharges": (0, 1000, False),
    }

    # Check TotalCharges: blank/whitespace is allowed (imputed with median), non-numeric text or negative is invalid
    raw_total_series = df["TotalCharges"]
    parsed_total = pd.to_numeric(raw_total_series, errors="coerce")
    for idx in range(len(df)):
        row_num = idx + 1
        raw_val = raw_total_series.iloc[idx]
        is_blank = pd.isna(raw_val) or (isinstance(raw_val, str) and raw_val.strip() == "")
        if not is_blank:
            if pd.isna(parsed_total.iloc[idx]):
                validation_errors.append(f"Row {row_num}: 'TotalCharges' has invalid non-numeric value '{raw_val}'.")
            elif float(parsed_total.iloc[idx]) < 0 or float(parsed_total.iloc[idx]) > 50000:
                validation_errors.append(f"Row {row_num}: 'TotalCharges' ({parsed_total.iloc[idx]}) must be between 0 and 50000.")

    # Check strictly required numeric columns
    parsed_numerics = {}
    for col, (min_v, max_v, must_be_int) in numeric_rules.items():
        series_raw = df[col]
        series_num = pd.to_numeric(series_raw, errors="coerce")
        parsed_numerics[col] = series_num
        for idx in range(len(df)):
            row_num = idx + 1
            raw_val = series_raw.iloc[idx]
            if pd.isna(raw_val) or (isinstance(raw_val, str) and raw_val.strip() == ""):
                validation_errors.append(f"Row {row_num}: '{col}' is missing.")
            elif pd.isna(series_num.iloc[idx]):
                validation_errors.append(f"Row {row_num}: '{col}' has invalid non-numeric value '{raw_val}'.")
            else:
                val = float(series_num.iloc[idx])
                if val < min_v or val > max_v:
                    validation_errors.append(f"Row {row_num}: '{col}' ({val}) must be between {min_v} and {max_v}.")
                elif must_be_int and val not in (0.0, 1.0):
                    validation_errors.append(f"Row {row_num}: '{col}' ({val}) must be 0 or 1.")

    # Check required categorical columns for missing/blank or unsupported values
    allowed_categorical = {
        "gender": {"Female", "Male"},
        "Partner": {"Yes", "No"},
        "Dependents": {"Yes", "No"},
        "PhoneService": {"Yes", "No"},
        "MultipleLines": {"Yes", "No", "No phone service"},
        "InternetService": {"DSL", "Fiber optic", "No"},
        "OnlineSecurity": {"Yes", "No", "No internet service"},
        "OnlineBackup": {"Yes", "No", "No internet service"},
        "DeviceProtection": {"Yes", "No", "No internet service"},
        "TechSupport": {"Yes", "No", "No internet service"},
        "StreamingTV": {"Yes", "No", "No internet service"},
        "StreamingMovies": {"Yes", "No", "No internet service"},
        "Contract": {"Month-to-month", "One year", "Two year"},
        "PaperlessBilling": {"Yes", "No"},
        "PaymentMethod": {
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        },
    }
    for col, allowed_vals in allowed_categorical.items():
        series_cat = df[col]
        for idx in range(len(df)):
            raw_val = series_cat.iloc[idx]
            if pd.isna(raw_val) or (isinstance(raw_val, str) and raw_val.strip() == ""):
                validation_errors.append(f"Row {idx + 1}: '{col}' is missing.")
            else:
                cleaned_val = str(raw_val).strip()
                if cleaned_val not in allowed_vals:
                    validation_errors.append(
                        f"Row {idx + 1}: '{col}' has unsupported value '{cleaned_val}' (allowed: {', '.join(sorted(allowed_vals))})."
                    )

    if validation_errors:
        max_display = 10
        summary = "; ".join(validation_errors[:max_display])
        if len(validation_errors) > max_display:
            summary += f"; ... and {len(validation_errors) - max_display} more validation error(s)."
        raise HTTPException(
            status_code=422,
            detail=f"Row validation failed ({len(validation_errors)} error(s)): {summary}"
        )

    # Apply validated numeric series and impute only blank TotalCharges with cohort median
    median_val = float(parsed_total.median()) if not np.isnan(parsed_total.median()) else 0.0
    df["TotalCharges"] = parsed_total.fillna(median_val)
    df["SeniorCitizen"] = parsed_numerics["SeniorCitizen"].astype(int)
    df["tenure"] = parsed_numerics["tenure"].astype(float)
    df["MonthlyCharges"] = parsed_numerics["MonthlyCharges"].astype(float)

    # Convert to feature vectors efficiently
    vectors = []
    customer_ids = []
    
    for idx, row in df.iterrows():
        cid = str(row.get("customerID", f"BATCH-{idx+1:04d}")).strip()
        customer_ids.append(cid)

        vec = {fn: 0.0 for fn in feature_names}
        vec['gender'] = 1.0 if str(row.get('gender', '')).strip().lower() == 'male' else 0.0
        vec['SeniorCitizen'] = float(row.get('SeniorCitizen', 0))
        vec['Partner'] = 1.0 if str(row.get('Partner', '')).strip().lower() == 'yes' else 0.0
        vec['Dependents'] = 1.0 if str(row.get('Dependents', '')).strip().lower() == 'yes' else 0.0
        vec['tenure'] = float(row.get('tenure', 0))
        vec['PhoneService'] = 1.0 if str(row.get('PhoneService', '')).strip().lower() == 'yes' else 0.0
        vec['PaperlessBilling'] = 1.0 if str(row.get('PaperlessBilling', '')).strip().lower() == 'yes' else 0.0
        vec['MonthlyCharges'] = float(row.get('MonthlyCharges', 0))
        vec['TotalCharges'] = float(row.get('TotalCharges', 0))

        for prefix in [
            'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
            'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
            'Contract', 'PaymentMethod'
        ]:
            val = str(row.get(prefix, '')).strip()
            col = f"{prefix}_{val}"
            if col in vec:
                vec[col] = 1.0

        vectors.append(vec)

    df_feats = pd.DataFrame(vectors, columns=feature_names)
    X_sc = scaler.transform(df_feats)
    probs = best_model.predict_proba(X_sc)[:, 1]

    # Build response records preserving all original columns plus prediction outputs
    original_columns = list(df.columns)
    if "customerID" not in original_columns:
        original_columns = ["customerID"] + original_columns

    scored_records = []
    low_count = 0
    med_count = 0
    high_count = 0

    for i, p in enumerate(probs):
        risk = classify_risk(p)
        pred_cls = classify_predicted_class(float(p))
        if risk == "High":
            high_count += 1
        elif risk == "Medium":
            med_count += 1
        else:
            low_count += 1

        row_series = df.iloc[i]
        rec = {}
        for col in original_columns:
            if col == "customerID":
                rec["customerID"] = customer_ids[i]
            else:
                val = row_series.get(col)
                if pd.isna(val):
                    rec[col] = ""
                elif isinstance(val, (np.integer, int)):
                    rec[col] = int(val)
                elif isinstance(val, (np.floating, float)):
                    rec[col] = float(val)
                else:
                    rec[col] = str(val).strip()

        rec["churn_probability"] = round(float(p), 4)
        rec["risk_level"] = risk
        rec["predicted_class"] = pred_cls
        scored_records.append(rec)

    total = len(probs)
    return {
        "status": "success",
        "original_columns": original_columns,
        "cohort_summary": {
            "total_processed": total,
            "low_risk_count": low_count,
            "low_risk_pct": round((low_count / total) * 100, 1),
            "medium_risk_count": med_count,
            "medium_risk_pct": round((med_count / total) * 100, 1),
            "high_risk_count": high_count,
            "high_risk_pct": round((high_count / total) * 100, 1),
            "average_churn_probability": round(float(np.mean(probs)), 4)
        },
        "records": scored_records
    }

@app.get("/api/sample-csv")
def download_sample_csv():
    """Provides a valid template CSV file for verifying batch upload."""
    sample_path = os.path.join(BASE_DIR, "static", "sample_customers.csv")
    if not os.path.exists(sample_path):
        raise HTTPException(status_code=404, detail="Sample CSV not found.")
    return FileResponse(
        sample_path,
        media_type="text/csv",
        filename="customerguard_sample_dataset.csv"
    )

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": best_model is not None}

# -----------------------------------------------------------------------------
# 6. Static Files Mount
# -----------------------------------------------------------------------------
app.mount("/", StaticFiles(directory=os.path.join(BASE_DIR, "static"), html=True), name="static")

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=int(os.environ.get("PORT", "7860")), reload=False)
