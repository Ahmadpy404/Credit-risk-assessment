"""
Credit Risk Prediction Module
------------------------------
Loads the saved Random Forest model + preprocessor and provides a clean
predict_credit_risk() function for single or multiple customers.
"""

import pandas as pd
import numpy as np
import joblib
import os
import warnings

warnings.filterwarnings("ignore")

MODEL_PATH = os.path.join(os.path.dirname(__file__), "credit_risk_model.pkl")
PREPROCESSOR_PATH = os.path.join(os.path.dirname(__file__), "preprocessor.pkl")
EMP_MEDIAN_PATH = os.path.join(os.path.dirname(__file__), "emp_length_median.pkl")
INT_RATE_MEDIAN_PATH = os.path.join(os.path.dirname(__file__), "int_rate_median.pkl")

_artifacts_cache = None

def load_all_artifacts():
    """Load and cache model artifacts from disk."""
    global _artifacts_cache
    if _artifacts_cache is None:
        model = joblib.load(MODEL_PATH)
        preprocessor = joblib.load(PREPROCESSOR_PATH)
        
        # Load medians if present, else fallback to defaults
        emp_median = joblib.load(EMP_MEDIAN_PATH) if os.path.exists(EMP_MEDIAN_PATH) else 4.0
        int_median = joblib.load(INT_RATE_MEDIAN_PATH) if os.path.exists(INT_RATE_MEDIAN_PATH) else 10.99
        
        _artifacts_cache = {
            "model": model,
            "preprocessor": preprocessor,
            "emp_length_median": emp_median,
            "int_rate_median": int_median
        }
    return _artifacts_cache


def predict_credit_risk(new_data, threshold=0.5, artifacts=None):
    """
    Predict credit risk for one or more customers.

    Parameters
    ----------
    new_data : dict or list[dict] or pd.DataFrame
        Raw feature values, same columns as the original CSV:
        person_age, person_income, person_home_ownership, person_emp_length,
        loan_intent, loan_grade, loan_amnt, loan_int_rate, loan_percent_income,
        cb_person_default_on_file, cb_person_cred_hist_length

    threshold : float (default 0.5)
        Probability threshold above which loan is classified as RISKY.

    artifacts : dict, optional
        Pre-loaded artifacts dictionary. If None, loads from disk/cache.

    Returns
    -------
    pd.DataFrame with columns: prediction ("SAFE"/"RISKY"), risk_probability
    """
    if artifacts is None:
        artifacts = load_all_artifacts()

    model = artifacts["model"]
    preprocessor = artifacts["preprocessor"]
    emp_length_median = artifacts["emp_length_median"]
    int_rate_median = artifacts["int_rate_median"]

    # 1. Normalize input into a DataFrame
    if isinstance(new_data, dict):
        df = pd.DataFrame([new_data])
    elif isinstance(new_data, list):
        df = pd.DataFrame(new_data)
    elif isinstance(new_data, pd.DataFrame):
        df = new_data.copy()
    else:
        raise ValueError("new_data must be a dict, list of dicts, or DataFrame")

    # Ensure required columns exist
    required_cols = [
        "person_age", "person_income", "person_home_ownership", "person_emp_length",
        "loan_intent", "loan_grade", "loan_amnt", "loan_int_rate", "loan_percent_income",
        "cb_person_default_on_file", "cb_person_cred_hist_length"
    ]
    
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise KeyError(f"Input data is missing required columns: {missing_cols}")

    # 2. Feature engineering (same sequence as model training)
    # Indicator BEFORE filling missing values
    df["emp_length_missing"] = df["person_emp_length"].isnull().astype(int)

    # Fill missing values using training medians
    df["person_emp_length"] = df["person_emp_length"].fillna(emp_length_median)
    df["loan_int_rate"] = df["loan_int_rate"].fillna(int_rate_median)

    # Log-transform income
    df["person_income_log"] = np.log1p(df["person_income"])

    # Drop raw income column (model trained on log version)
    df_transformed = df.drop(columns=["person_income"])

    # 3. Apply fitted preprocessor (scaling + one-hot encoding)
    processed = preprocessor.transform(df_transformed)

    # 4. Predict probabilities & classes
    probabilities = model.predict_proba(processed)[:, 1]
    predictions = np.where(probabilities >= threshold, "RISKY", "SAFE")

    result = pd.DataFrame({
        "prediction": predictions,
        "risk_probability": np.round(probabilities, 4)
    })
    return result


if __name__ == "__main__":
    sample_customer = {
        "person_age": 25,
        "person_income": 45000,
        "person_home_ownership": "RENT",
        "person_emp_length": 3.0,
        "loan_intent": "MEDICAL",
        "loan_grade": "C",
        "loan_amnt": 15000,
        "loan_int_rate": 13.5,
        "loan_percent_income": 0.33,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 3
    }

    output = predict_credit_risk(sample_customer)
    print("Sample Customer Risk Assessment:")
    print(output)
