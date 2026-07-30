# 💳 Credit Risk Assessment & Scoring System

An end-to-end Machine Learning web application designed to evaluate loan applicants' creditworthiness and predict loan default risk (`SAFE` vs `RISKY`) with precise risk probability scoring.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)

---

## 📌 Project Overview

The **Credit Risk Assessment System** leverages Machine Learning to automate the loan evaluation process for financial institutions, banks, and fintech platforms. By analyzing 11 key financial and credit attributes, the system provides real-time risk predictions, probability scores, and actionable risk factor insights.

### 👥 Project Architecture & Development
- **Backend, Data Cleaning & Model Training**: Manually developed and trained by **Ahmad**. Covers Exploratory Data Analysis (EDA), missing value median imputations, log income transformation, One-Hot Encoding, StandardScaler, and training a Random Forest Classifier model on ~32,500 historical credit records.
- **Frontend Dashboard**: Developed using **Streamlit** with AI assistance to create an executive-grade glassmorphism financial UI.

---

## ✨ Key Features

1. 🎯 **Single Applicant Risk Profiler**:
   - Interactive form to input applicant age, income, employment length, loan purpose, grade, amount, interest rate, and credit history.
   - Live **Loan-to-Income Ratio** calculation.
   - Quick **Preset Profiles** (*Low Risk*, *High Risk*, *Sample Applicant*).
   - High-visibility decision banner (`🟢 SAFE / APPROVED` vs `🔴 HIGH RISK / REJECTED`), risk score gauge, and custom risk factor insights.

2. 📁 **Batch File Processing**:
   - Upload any dataset (`.csv`) containing multiple applicant records.
   - Automated batch prediction for hundreds of applicants simultaneously.
   - Portfolio summary metrics (Total Processed, Approved Count, Flagged Count, Avg Risk Score).
   - Filterable results table and one-click **CSV Download** for prediction reports.

3. 🎛️ **Configurable Risk Threshold**:
   - Sidebar slider to adjust decision boundaries (`0.10` to `0.90`). Allows risk officers to tune sensitivity based on institutional risk tolerance.

4. 📊 **Model & Pipeline Analytics**:
   - Full documentation of feature transformations, imputation logic, and input attribute references.

---

## 🛠️ Tech Stack

- **Language**: Python 3.10+
- **Machine Learning**: `Scikit-Learn`, `Random Forest Classifier`
- **Data Engineering**: `Pandas`, `NumPy`
- **Model Serialization**: `Joblib`
- **Web Frontend**: `Streamlit`

---

## 📂 Repository Structure

```text
Credit-risk-assessment/
│── app.py                         # Streamlit Web Application (Frontend)
│── predict.py                     # Prediction Backend Engine & Pipeline Loader
│── Credit_Risk_Model_Training.ipynb# Model Training & EDA Jupyter Notebook
│── credit_risk_model.pkl          # Trained Random Forest Classifier Model
│── preprocessor.pkl               # Fitted ColumnTransformer (Scaler + OneHotEncoder)
│── emp_length_median.pkl          # Saved Imputation Median for Employment Length
│── int_rate_median.pkl            # Saved Imputation Median for Interest Rate
│── credit_risk_dataset.csv        # Dataset used for training
│── sample.csv                     # Sample CSV template for batch evaluation
│── requirements.txt               # Python package dependencies
└── README.md                      # Project documentation
```

---

## ⚙️ Installation & Local Setup

### 1. Clone the Repository
```bash
git clone https://github.com/Ahmadpy404/Credit-risk-assessment.git
cd Credit-risk-assessment
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch the Streamlit App
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 🔬 Model & Preprocessing Pipeline

The machine learning pipeline applies the following data transformations:

1. **Log Transformation**: Income feature (`person_income`) is log-transformed using `np.log1p()` to handle skewness.
2. **Missing Value Imputation**: Missing values in `person_emp_length` and `loan_int_rate` are imputed using precomputed training medians (`4.0` years and `10.99%`).
3. **Categorical Encoding**: One-Hot Encoding applied to `person_home_ownership`, `loan_intent`, `loan_grade`, and `cb_person_default_on_file`.
4. **Feature Scaling**: Numerical columns standardized using `StandardScaler`.
5. **Classification Model**: Trained using `RandomForestClassifier`.

---

## 📄 License & Attribution

Developed by **Ahmad**. Built for educational and portfolio demonstration purposes.
