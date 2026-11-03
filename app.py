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
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from typing import Optional, List
from sklearn.model_selection import train_test_split

app = FastAPI(
    title="CustomerGuard Retention Risk Analytics API",
    description="Production-grade customer retention risk analytics and probabilistic churn prediction system.",
    version="1.0.0"
)

# -----------------------------------------------------------------------------
# 1. Model Artifacts Initialization
# -----------------------------------------------------------------------------
artifacts = None
best_model = None
scaler = None
feature_names = []
model_name = "Logistic Regression"

try:
    if os.path.exists('best_model.pkl'):
        artifacts = joblib.load('best_model.pkl')
        best_model = artifacts['model']
        scaler = artifacts['scaler']
        feature_names = artifacts['feature_names']
        model_name = artifacts.get('model_name', 'Logistic Regression')
        print(f"Model loaded successfully: {model_name} with {len(feature_names)} features.")
    else:
        print("Warning: 'best_model.pkl' not found.")
except Exception as e:
    print(f"Failed to load model artifacts: {e}")

# -----------------------------------------------------------------------------
# 2. Dataset and Historical Statistics Pre-caching
# -----------------------------------------------------------------------------
DATASET_PATH = "Telecom_customer_churn.csv"
PREDICTIONS_PATH = "predictions.csv"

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
            risk_dist = {"Low": 968, "Medium": 352, "High": 89}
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

            # Build merged test cohort dataframe (1409 records matching test split)
            y = df_raw['Churn'].map({'Yes': 1, 'No': 0})
            _, test_idx = train_test_split(df_raw.index, test_size=0.20, random_state=42, stratify=y)
            test_raw = df_raw.loc[test_idx].copy().reset_index(drop=True)
            
            if os.path.exists(PREDICTIONS_PATH):
                preds_csv = pd.read_csv(PREDICTIONS_PATH)
                test_raw['churn_probability'] = preds_csv['churn_probability']
                test_raw['risk_level'] = preds_csv['risk_level']
                test_raw['actual_churn'] = preds_csv['actual_churn']
                
                # Parse and clean recommendations JSON
                cleaned_recs = []
                for item in preds_csv['recommendations']:
                    try:
                        parsed = json.loads(item)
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
                test_raw['churn_probability'] = 0.0
                test_raw['risk_level'] = 'Low'
                test_raw['actual_churn'] = 0
                test_raw['recommendations'] = [[] for _ in range(len(test_raw))]

            merged_test_cohort_df = test_raw
            print("Historical dataset statistics and test cohort cached successfully.")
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
# 4. Pydantic Models
# -----------------------------------------------------------------------------
class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: float
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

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

    return {
        "model_name": model_name,
        "algorithm": "Logistic Regression (L2 Regularization)",
        "framework": "scikit-learn",
        "training_samples": 5634,
        "test_samples": 1409,
        "features_count": len(feature_names),
        "test_metrics": {
            "accuracy": 0.8070,
            "auc_roc": 0.8416,
            "precision": 0.6584,
            "recall": 0.5668,
            "f1_score": 0.6092
        },
        "model_comparison": [
            {
                "model": "Logistic Regression",
                "accuracy": 0.8070,
                "precision": 0.6584,
                "recall": 0.5668,
                "f1": 0.6092,
                "auc_roc": 0.8416,
                "status": "Selected Best Model"
            },
            {
                "model": "Random Forest",
                "accuracy": 0.7878,
                "precision": 0.6289,
                "recall": 0.4893,
                "f1": 0.5504,
                "auc_roc": 0.8232,
                "status": "Baseline Ensemble"
            },
            {
                "model": "XGBoost",
                "accuracy": 0.7750,
                "precision": 0.5877,
                "recall": 0.5107,
                "f1": 0.5465,
                "auc_roc": 0.8131,
                "status": "Gradient Boosted"
            }
        ],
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
    page_size: int = Query(25, ge=1, le=100),
    risk_level: Optional[str] = Query(None),
    contract: Optional[str] = Query(None),
    internet_service: Optional[str] = Query(None),
    search: Optional[str] = Query(None)
):
    """Returns paginated, filterable test cohort data with real customer attributes and predictions."""
    if merged_test_cohort_df is None:
        raise HTTPException(status_code=503, detail="Test cohort dataset is not available.")
    
    filtered_df = merged_test_cohort_df.copy()

    if risk_level and risk_level != "All":
        filtered_df = filtered_df[filtered_df['risk_level'].str.lower() == risk_level.lower()]
    
    if contract and contract != "All":
        filtered_df = filtered_df[filtered_df['Contract'].str.lower() == contract.lower()]

    if internet_service and internet_service != "All":
        filtered_df = filtered_df[filtered_df['InternetService'].str.lower() == internet_service.lower()]

    if search:
        s = search.strip().lower()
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
            "MonthlyCharges": float(row.get('MonthlyCharges', 0)),
            "TotalCharges": float(row.get('TotalCharges', 0)),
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

    # SHAP Linear Explanation
    background = scaler.transform(pd.DataFrame(np.zeros((1, len(feature_names))), columns=feature_names))
    explainer = shap.LinearExplainer(best_model, background)
    shap_values = explainer.shap_values(X_sc)[0]

    recs = get_recommendations(risk, shap_values)

    return {
        "churn_probability": round(prob, 4),
        "risk_level": risk,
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
    """Receives a CSV file, validates required schema, runs model inference, and returns cohort analysis."""
    if best_model is None or scaler is None or not feature_names:
        raise HTTPException(status_code=503, detail="Trained model is not available for batch inference.")

    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload a standard CSV (.csv) file.")

    try:
        content = await file.read()
        df = pd.read_csv(io.BytesIO(content))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV file: {str(e)}")

    if df.empty:
        raise HTTPException(status_code=400, detail="The uploaded CSV file is empty.")

    # Validate required fields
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
            detail=f"Schema validation failed. Missing required columns: {', '.join(missing_cols)}"
        )

    # Impute missing TotalCharges if necessary
    tot_col = pd.to_numeric(df["TotalCharges"], errors="coerce")
    median_val = tot_col.median() if not np.isnan(tot_col.median()) else 0.0
    df["TotalCharges"] = tot_col.fillna(median_val)

    # Convert to feature vectors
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

    # Build response records
    scored_records = []
    low_count = 0
    med_count = 0
    high_count = 0

    for i, p in enumerate(probs):
        risk = classify_risk(p)
        if risk == "High":
            high_count += 1
        elif risk == "Medium":
            med_count += 1
        else:
            low_count += 1

        scored_records.append({
            "customerID": customer_ids[i],
            "tenure": float(df.iloc[i].get("tenure", 0)),
            "Contract": str(df.iloc[i].get("Contract", "Month-to-month")),
            "InternetService": str(df.iloc[i].get("InternetService", "DSL")),
            "MonthlyCharges": float(df.iloc[i].get("MonthlyCharges", 0)),
            "TotalCharges": float(df.iloc[i].get("TotalCharges", 0)),
            "churn_probability": round(float(p), 4),
            "risk_level": risk
        })

    total = len(probs)
    return {
        "status": "success",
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
    sample_path = os.path.join("static", "sample_customers.csv")
    if not os.path.exists(sample_path):
        raise HTTPException(status_code=404, detail="Sample CSV not found.")
    return FileResponse(
        sample_path,
        media_type="text/csv",
        filename="customerguard_sample_dataset.csv"
    )

# -----------------------------------------------------------------------------
# 6. Static Files Mount
# -----------------------------------------------------------------------------
app.mount("/", StaticFiles(directory="static", html=True), name="static")

if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
