# Project Logbook – Semester Project

### **Project Title: CustomerGuard – AI/ML-Based Customer Churn Prediction and Retention Risk Analytics**

| Sr. No. | Contents | Date |
|---|---|---|
| 1 | Project Group Formation |  |
| 2 | Project Topic Finalization |  |
| 3 | Identified and analyzed the functional and non-functional requirements of the proposed customer churn prediction system |  |
| 4 | Designed the overall system architecture, workflow, data-processing pipeline, and module interactions |  |
| 5 | Implementation Phase – I: Collected and explored the IBM Telco Customer Churn dataset, performed preprocessing, and developed and evaluated machine learning models |  |
| 6 | Developed the web interface and integrated the trained machine learning model with the backend |  |
| 7 | Implementation Phase – II: Developed the dashboard, customer churn assessment, model explainability, and what-if simulation modules |  |
| 8 | Implementation Phase – III: Implemented CSV batch prediction, customer risk analysis, filtering, and prediction export functionality |  |
| 9 | Conducted functional, integration, validation, security, and responsive interface testing |  |
| 10 | Evaluated machine learning model performance and analyzed results using classification metrics and explainability techniques |  |
| 11 | Prepared project documentation, finalized the application, and summarized conclusions and future scope |  |

---

# CustomerGuard – AI/ML-Based Customer Churn Prediction and Retention Risk Analytics

## 1. Overview

CustomerGuard is an AI/ML-powered customer churn prediction and retention risk analytics web application designed to identify customers who are likely to discontinue a company's services.

The system uses machine learning techniques to analyze customer information, service subscriptions, billing details, contract types, payment methods, and other relevant attributes to estimate the probability of customer churn.

It provides individual customer assessment, batch prediction through CSV uploads, interactive dashboards, risk categorization, and model explainability. These features help organizations understand customer behavior, identify high-risk customers, and make more informed customer retention decisions.

The project uses the IBM Telco Customer Churn dataset and a trained Logistic Regression model selected through model comparison.

## 2. Objectives

- Predict the likelihood of customer churn using machine learning.
- Identify customers with high, medium, and low churn risk.
- Provide individual and batch customer churn predictions.
- Visualize customer churn patterns through an interactive dashboard.
- Explain the factors influencing individual predictions using SHAP.
- Provide a what-if simulator to explore how changes in customer attributes affect predicted churn probability.
- Help organizations make data-driven customer retention decisions.

## 3. Features

- Individual Customer Churn Prediction
- CSV-Based Batch Prediction
- Customer Risk Classification
- Churn Probability Calculation
- Interactive Analytics Dashboard
- Customer Search and Filtering
- Customer-Level Risk Assessment
- SHAP-Based Model Explainability
- What-If Scenario Simulation
- CSV Prediction Export
- Model Performance Visualization
- Responsive Web Interface
- Input Validation and Error Handling

## 4. Project Architecture

```text
             User
              |
              v
       CustomerGuard Web UI
              |
       +------+------+
       |             |
       v             v
 Individual       CSV Batch
 Assessment      Upload
       |             |
       +------+------+
              |
              v
       FastAPI Backend
              |
              v
      Input Validation
              |
              v
     Data Preprocessing
              |
              v
     Trained ML Pipeline
       (Logistic Regression)
              |
              v
      Churn Probability
              |
              v
       Risk Classification
      High / Medium / Low
              |
       +------+------+
       |             |
       v             v
  SHAP-Based      Dashboard &
  Explanation     Analytics
       |             |
       +------+------+
              |
              v
       Display Results
              |
              v
     Download Predictions
```

## 5. Technology Stack

### Frontend
- HTML5
- CSS3
- JavaScript (ES6)
- Responsive Web Design
- SVG-Based Data Visualizations

### Backend
- Python
- FastAPI
- Uvicorn
- Pydantic

### Machine Learning and Data Processing
- Scikit-learn
- Pandas
- NumPy
- XGBoost
- SHAP
- Joblib

### Data Visualization
- Matplotlib
- Seaborn
- JavaScript-based dashboard visualizations

### Development and Testing
- Jupyter Notebook
- Python
- CSV Dataset
- API and functional testing

## 6. Dataset

The project uses the **IBM Telco Customer Churn dataset**, which contains customer information related to telecommunications services.

Dataset details:

- Total Records: 7,043
- Original Features: 21 columns
- Target Variable: Churn
- Prediction Classes: Yes (Churn) and No (Retained)

The dataset contains information such as:

- Customer demographics
- Gender and senior citizen status
- Partner and dependent information
- Tenure
- Internet and phone services
- Contract type
- Payment method
- Monthly charges
- Total charges
- Customer churn status

The dataset is used for model development, evaluation, and customer churn analysis.

## 7. Machine Learning Workflow

### 7.1 Data Collection
Collected the IBM Telco Customer Churn dataset containing customer service, billing, contract, and demographic information.

### 7.2 Data Preprocessing
- Handled missing values in the TotalCharges column.
- Converted numerical attributes into appropriate data types.
- Encoded binary categorical variables.
- Applied one-hot encoding to categorical features.
- Prepared the final feature set for model training.

### 7.3 Model Development
Implemented and compared the following machine learning algorithms:

- Logistic Regression
- Random Forest Classifier
- XGBoost Classifier

Logistic Regression was selected as the final model based on the model evaluation results.

### 7.4 Model Evaluation
Evaluated model performance using:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC Score
- Confusion Matrix

### 7.5 Model Explainability
Integrated SHAP (SHapley Additive exPlanations) to identify the features contributing to individual churn predictions.

### 7.6 Deployment
Integrated the trained machine learning model into a FastAPI backend and developed a responsive web application for customer churn prediction and analysis.

## 8. Project Structure

```text
CustomerGuard/
│
├── app.py
├── requirements.txt
├── README.md
│
├── best_model.pkl
├── Telecom_customer_churn.csv
├── predictions.csv
│
├── CustomerGuard_Colab.py
├── CustomerGuard_Churn_Prediction.ipynb
│
├── static/
│   ├── index.html
│   ├── style.css
│   ├── script.js
│   ├── favicon.svg
│   └── sample_customers.csv
│
└── docs/
    └── PROJECT_EXPLANATION_GUIDE.md
```

*Note: This represents the intended project organization. Adjust filenames and folders to match the actual final repository.*

## 9. Installation and Setup

### Clone Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>

cd CustomerGuard
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Web Application

```bash
uvicorn app:app --reload
```

### Open in Browser

```text
http://127.0.0.1:8000
```

## 10. Prediction Process

1. The user opens the CustomerGuard web application.
2. The user enters customer details or uploads a compatible CSV file.
3. The backend validates the supplied customer information.
4. The input data is preprocessed using the same feature transformation used during model development.
5. The trained Logistic Regression model calculates the churn probability.
6. The customer is categorized into High, Medium, or Low risk.
7. SHAP explanations identify important factors influencing individual predictions.
8. Results are displayed through the web interface and can be exported as a CSV file.

## 11. Model Performance Metrics

The final selected Logistic Regression model achieved the following evaluation results on the held-out test dataset:

| Metric | Value |
|---|---:|
| Accuracy | 73.88% |
| Recall | 78.07% |
| F1 Score | 61.34% |
| ROC-AUC Score | 0.8412 |

**Model:** Logistic Regression

**Test Dataset Size:** 1,409 customers

These results indicate that the model can identify a substantial proportion of customers who actually churned. The ROC-AUC score indicates good discrimination between churn and non-churn customers.

*Note: These are test-set evaluation metrics, not guaranteed real-world prediction performance.*

## 12. Applications

- Telecommunications Companies
- Customer Relationship Management (CRM)
- Subscription-Based Businesses
- Internet and Service Providers
- Customer Retention Analysis
- Business Intelligence and Analytics
- Marketing and Customer Engagement Teams

## 13. Limitations

- The application currently supports the IBM Telco-compatible CSV schema rather than arbitrary datasets.
- Prediction quality depends on the quality and representativeness of the training dataset.
- The model identifies churn risk but cannot guarantee that a customer will leave.
- What-if simulation shows changes in model predictions and does not establish causal relationships.
- Batch prediction results are maintained in browser memory rather than a permanent database.

## 14. Future Scope

- Integrate additional customer datasets from different industries.
- Add database support for persistent prediction history.
- Implement user authentication and role-based access.
- Introduce automated model retraining and monitoring.
- Integrate more advanced machine learning and ensemble techniques.
- Develop automated customer retention recommendation strategies.
- Deploy the application on a cloud platform.
- Add real-time integration with CRM systems.

## 15. Conclusion

CustomerGuard demonstrates how machine learning can be applied to customer churn prediction and retention risk analysis. The system combines data preprocessing, machine learning, explainable AI, interactive visualization, and web application development into a single platform.

By providing individual customer predictions, batch analysis, risk categorization, SHAP explanations, and what-if simulations, the application helps users understand customer churn patterns and make informed retention decisions.

The project provides a practical demonstration of applying AI/ML techniques to a real-world business problem.

## 16. Team Members

- Pranav Chaudhari
- Darshan Shinde
- Harsh Mali
- Pratik Nikwade

## 17. Authors and Academic Details

**College:** R C Patel Institute of Technology

**Department:** Computer Science and Engineering (Data Science)

**Project Guide:** Prof. Priyanka D. Lanjewar

**Academic Year:** 2025–2026

---

## 18. License

This project is developed for academic and research purposes.
