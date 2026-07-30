import streamlit as st
import pandas as pd
import numpy as np
import os
import warnings
import io

warnings.filterwarnings("ignore")

# Import prediction logic from predict.py
from predict import load_all_artifacts, predict_credit_risk

# ---------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="Credit Risk Assessment System",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern financial dashboard styling
st.markdown("""
<style>
    /* Global Styles */
    .main {
        background-color: #0f172a;
    }
    
    /* Main Header Container */
    .header-box {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-radius: 16px;
        padding: 24px 32px;
        margin-bottom: 24px;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.3);
    }
    .header-title {
        color: #f8fafc;
        font-size: 2.2rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .header-subtitle {
        color: #94a3b8;
        font-size: 1.05rem;
        margin-top: 6px;
        margin-bottom: 0;
    }
    .badge {
        background-color: #3b82f6;
        color: #ffffff;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 4px 10px;
        border-radius: 20px;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        display: inline-block;
        margin-bottom: 8px;
    }

    /* Result Card Styles */
    .result-card-safe {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.1) 0%, rgba(6, 78, 59, 0.2) 100%);
        border: 2px solid #10b981;
        border-radius: 16px;
        padding: 24px;
        text-align: center;
        margin-top: 16px;
        margin-bottom: 20px;
    }
    .result-card-risky {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.1) 0%, rgba(127, 29, 29, 0.2) 100%);
        border: 2px solid #ef4444;
        border-radius: 16px;
        padding: 24px;
        text-align: center;
        margin-top: 16px;
        margin-bottom: 20px;
    }
    .result-title-safe {
        color: #34d399;
        font-size: 2rem;
        font-weight: 800;
        margin: 0;
    }
    .result-title-risky {
        color: #f87171;
        font-size: 2rem;
        font-weight: 800;
        margin: 0;
    }
    .result-sub {
        color: #cbd5e1;
        font-size: 1.1rem;
        margin-top: 8px;
    }

    /* Metric Cards */
    .metric-container {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 16px;
        text-align: center;
    }
    .metric-label {
        color: #94a3b8;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
    }
    .metric-value {
        color: #f8fafc;
        font-size: 1.6rem;
        font-weight: 700;
        margin-top: 4px;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# Load Cached ML Model Artifacts
# ---------------------------------------------------------
@st.cache_resource
def get_model_artifacts():
    try:
        return load_all_artifacts()
    except Exception as e:
        st.error(f"Error loading model files: {e}")
        return None

artifacts = get_model_artifacts()

# ---------------------------------------------------------
# Header Section
# ---------------------------------------------------------
st.markdown("""
<div class="header-box">
    <span class="badge">FINANCIAL AI ENGINE</span>
    <h1 class="header-title">Credit Risk Assessment System</h1>
    <p class="header-subtitle">Evaluate loan applicant creditworthiness using Machine Learning classification algorithms</p>
</div>
""", unsafe_allow_html=True)

# Check if model loaded properly
if artifacts is None:
    st.error("⚠️ Model artifacts missing or failed to load. Please verify `credit_risk_model.pkl` and `preprocessor.pkl` exist.")
    st.stop()

# ---------------------------------------------------------
# Sidebar Controls & Settings
# ---------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/isometric/100/bank-building.png", width=70)
    st.title("Risk Engine Settings")
    
    st.markdown("---")
    st.subheader("🎯 Risk Threshold Setting")
    risk_threshold = st.slider(
        "Decision Boundary (Risk Sensitivity)",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Probability score threshold for classifying applicant as RISKY. Lower values make risk detection stricter."
    )
    
    st.info(f"Applicants with risk score **≥ {risk_threshold:.2f}** will be flagged as **RISKY**.")
    
    st.markdown("---")
    st.subheader("📌 Model Information")
    st.markdown("""
    - **Algorithm**: Random Forest Classifier
    - **Features**: 11 Raw Attributes
    - **Preprocessing**: One-Hot Encoding + Standard Scaler + Log Income
    - **Artifact Status**: Loaded Successfully 🟢
    """)
    
    st.markdown("---")
    st.caption("Built with Python & Streamlit | Credit Risk AI v1.0")


# ---------------------------------------------------------
# Main Tabs Navigation
# ---------------------------------------------------------
tab_single, tab_batch, tab_analytics = st.tabs([
    "🎯 Single Applicant Assessment",
    "📁 Batch File Processing",
    "📊 Model & Pipeline Overview"
])


# =========================================================
# TAB 1: Single Applicant Assessment
# =========================================================
with tab_single:
    st.subheader("Applicant Details & Financial Inputs")
    st.caption("Fill in the applicant information below or select a quick preset to evaluate credit risk.")

    # Preset Selector Buttons
    col_p1, col_p2, col_p3, col_empty = st.columns([1, 1, 1, 2])
    
    if "preset_data" not in st.session_state:
        st.session_state["preset_data"] = {
            "age": 25,
            "income": 45000,
            "home": "RENT",
            "emp_len": 3.0,
            "intent": "MEDICAL",
            "grade": "C",
            "amnt": 15000,
            "int_rate": 13.5,
            "default_file": "N",
            "cred_hist": 3
        }

    with col_p1:
        if st.button("👤 Sample Applicant", use_container_width=True):
            st.session_state["preset_data"] = {
                "age": 25, "income": 45000, "home": "RENT", "emp_len": 3.0,
                "intent": "MEDICAL", "grade": "C", "amnt": 15000, "int_rate": 13.5,
                "default_file": "N", "cred_hist": 3
            }
            st.rerun()

    with col_p2:
        if st.button("🟢 Low Risk Profile", use_container_width=True):
            st.session_state["preset_data"] = {
                "age": 35, "income": 125000, "home": "MORTGAGE", "emp_len": 8.0,
                "intent": "VENTURE", "grade": "A", "amnt": 10000, "int_rate": 7.5,
                "default_file": "N", "cred_hist": 10
            }
            st.rerun()

    with col_p3:
        if st.button("🔴 High Risk Profile", use_container_width=True):
            st.session_state["preset_data"] = {
                "age": 22, "income": 18000, "home": "RENT", "emp_len": 1.0,
                "intent": "DEBTCONSOLIDATION", "grade": "E", "amnt": 20000, "int_rate": 18.5,
                "default_file": "Y", "cred_hist": 2
            }
            st.rerun()

    curr_p = st.session_state["preset_data"]

    # Input Form Layout (3 Columns)
    with st.form(key="credit_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("##### 👤 Personal Profile")
            person_age = st.number_input("Age (Years)", min_value=18, max_value=100, value=int(curr_p["age"]))
            person_income = st.number_input("Annual Income ($)", min_value=1000, max_value=5000000, value=int(curr_p["income"]), step=5000)
            person_emp_length = st.number_input("Employment Length (Years)", min_value=0.0, max_value=60.0, value=float(curr_p["emp_len"]), step=0.5)
            
            home_options = ["RENT", "OWN", "MORTGAGE", "OTHER"]
            home_idx = home_options.index(curr_p["home"]) if curr_p["home"] in home_options else 0
            person_home_ownership = st.selectbox("Home Ownership", options=home_options, index=home_idx)

        with col2:
            st.markdown("##### 🏦 Loan Request Details")
            loan_amnt = st.number_input("Loan Amount ($)", min_value=500, max_value=100000, value=int(curr_p["amnt"]), step=1000)
            
            intent_options = ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"]
            intent_idx = intent_options.index(curr_p["intent"]) if curr_p["intent"] in intent_options else 0
            loan_intent = st.selectbox("Loan Purpose / Intent", options=intent_options, index=intent_idx)

            grade_options = ["A", "B", "C", "D", "E", "F", "G"]
            grade_idx = grade_options.index(curr_p["grade"]) if curr_p["grade"] in grade_options else 0
            loan_grade = st.selectbox("Loan Grade", options=grade_options, index=grade_idx)

            loan_int_rate = st.number_input("Interest Rate (%)", min_value=4.0, max_value=35.0, value=float(curr_p["int_rate"]), step=0.5)

        with col3:
            st.markdown("##### 📜 Credit & Default History")
            default_options = ["N", "Y"]
            default_idx = default_options.index(curr_p["default_file"]) if curr_p["default_file"] in default_options else 0
            cb_person_default_on_file = st.selectbox("Historical Default on File?", options=default_options, index=default_idx, format_func=lambda x: "No (N)" if x=="N" else "Yes (Y)")

            cb_person_cred_hist_length = st.number_input("Credit History Length (Years)", min_value=0, max_value=50, value=int(curr_p["cred_hist"]))

            # Calculated Loan to Income Ratio
            calculated_ratio = round(loan_amnt / person_income, 4) if person_income > 0 else 0.0
            st.markdown(f"**Calculated Loan Percent Income**: `{calculated_ratio * 100:.1f}%`")
            loan_percent_income = st.number_input("Loan-to-Income Ratio (Override if needed)", min_value=0.0, max_value=1.5, value=float(calculated_ratio), step=0.01)

        st.markdown("---")
        submit_btn = st.form_submit_button("⚡ Assess Credit Risk", use_container_width=True, type="primary")

    if submit_btn:
        input_data = {
            "person_age": person_age,
            "person_income": person_income,
            "person_home_ownership": person_home_ownership,
            "person_emp_length": person_emp_length,
            "loan_intent": loan_intent,
            "loan_grade": loan_grade,
            "loan_amnt": loan_amnt,
            "loan_int_rate": loan_int_rate,
            "loan_percent_income": loan_percent_income,
            "cb_person_default_on_file": cb_person_default_on_file,
            "cb_person_cred_hist_length": cb_person_cred_hist_length
        }

        # Run Prediction
        with st.spinner("Processing risk analysis..."):
            res = predict_credit_risk(input_data, threshold=risk_threshold, artifacts=artifacts)
            pred_status = res.iloc[0]["prediction"]
            risk_prob = res.iloc[0]["risk_probability"]

        st.markdown("---")
        st.subheader("📋 Evaluation Results")

        # Result Banner
        if pred_status == "SAFE":
            st.markdown(f"""
            <div class="result-card-safe">
                <h2 class="result-title-safe">🟢 SAFE / APPROVED</h2>
                <p class="result-sub">Low probability of default ({risk_prob*100:.1f}% risk score). Applicant meets creditworthiness criteria.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-card-risky">
                <h2 class="result-title-risky">🔴 HIGH RISK / REJECTED</h2>
                <p class="result-sub">Elevated default likelihood ({risk_prob*100:.1f}% risk score). Above risk threshold ({risk_threshold*100:.0f}%).</p>
            </div>
            """, unsafe_allow_html=True)

        # Key Metrics Row
        mcol1, mcol2, mcol3, mcol4 = st.columns(4)
        with mcol1:
            st.markdown("""
            <div class="metric-container">
                <div class="metric-label">Risk Probability Score</div>
                <div class="metric-value">{:.1f}%</div>
            </div>
            """.format(risk_prob * 100), unsafe_allow_html=True)

        with mcol2:
            st.markdown("""
            <div class="metric-container">
                <div class="metric-label">Loan-to-Income Ratio</div>
                <div class="metric-value">{:.1f}%</div>
            </div>
            """.format(loan_percent_income * 100), unsafe_allow_html=True)

        with mcol3:
            st.markdown("""
            <div class="metric-container">
                <div class="metric-label">Risk Classification</div>
                <div class="metric-value" style="color: {};">{}</div>
            </div>
            """.format("#34d399" if pred_status=="SAFE" else "#f87171", pred_status), unsafe_allow_html=True)

        with mcol4:
            st.markdown("""
            <div class="metric-container">
                <div class="metric-label">Assessed Grade</div>
                <div class="metric-value">Grade {}</div>
            </div>
            """.format(loan_grade), unsafe_allow_html=True)

        # Risk Progress Gauge
        st.markdown("<br>", unsafe_allow_html=True)
        st.write("##### Risk Probability Gauge")
        st.progress(float(risk_prob))

        # Insights Box
        st.markdown("##### 💡 Key Risk Factor Analysis")
        insights = []
        if loan_percent_income > 0.35:
            insights.append("⚠️ **High Debt Ratio**: Loan amount represents more than 35% of annual income.")
        if loan_grade in ["D", "E", "F", "G"]:
            insights.append("⚠️ **Lower Credit Grade**: Loan grade assigned is low-tier.")
        if cb_person_default_on_file == "Y":
            insights.append("⚠️ **Prior Default Recorded**: Historical credit default on file increases default risk substantially.")
        if loan_int_rate > 14.0:
            insights.append("⚠️ **High Interest Rate**: Loan interest rate is above average (> 14%).")
        if person_emp_length < 2.0:
            insights.append("ℹ️ **Short Employment Duration**: Employment length is less than 2 years.")
            
        if not insights:
            st.success("✅ Solid financial profile: Low debt ratio, good interest rate, and clean credit history.")
        else:
            for item in insights:
                st.write(item)


# =========================================================
# TAB 2: Batch File Processing
# =========================================================
with tab_batch:
    st.subheader("Batch Loan Portfolio Risk Assessment")
    st.caption("Upload a CSV file containing multiple applicant records to generate automated batch risk predictions.")

    # Download Sample CSV
    sample_file_path = os.path.join(os.path.dirname(__file__), "sample.csv")
    if os.path.exists(sample_file_path):
        with open(sample_file_path, "rb") as f:
            sample_bytes = f.read()
        st.download_button(
            label="📥 Download Sample CSV Template",
            data=sample_bytes,
            file_name="credit_risk_sample_input.csv",
            mime="text/csv",
            help="Download a formatted sample CSV file to test batch predictions."
        )

    st.markdown("---")
    uploaded_file = st.file_uploader("Upload Applicants CSV File", type=["csv"])

    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
            st.write(f"**Uploaded File Preview** ({len(batch_df)} rows):")
            st.dataframe(batch_df.head(5), use_container_width=True)

            if st.button("🚀 Run Batch Risk Evaluation", type="primary"):
                with st.spinner("Processing batch predictions..."):
                    # Check if target column loan_status exists, keep it aside if present
                    eval_df = batch_df.copy()
                    
                    results = predict_credit_risk(eval_df, threshold=risk_threshold, artifacts=artifacts)
                    
                    # Combine results
                    final_df = pd.concat([batch_df, results], axis=1)

                st.success("✅ Batch Risk Evaluation Completed!")

                # Batch Summary Metrics
                total_count = len(final_df)
                safe_count = (final_df["prediction"] == "SAFE").sum()
                risky_count = (final_df["prediction"] == "RISKY").sum()
                avg_risk = final_df["risk_probability"].mean() * 100

                bcol1, bcol2, bcol3, bcol4 = st.columns(4)
                bcol1.metric("Total Applicants", total_count)
                bcol2.metric("Approved / SAFE 🟢", safe_count)
                bcol3.metric("Flagged / RISKY 🔴", risky_count)
                bcol4.metric("Avg Risk Score", f"{avg_risk:.1f}%")

                st.markdown("---")
                st.subheader("Batch Prediction Results Table")
                
                # Filter by Status
                filter_status = st.selectbox("Filter Results by Status:", ["ALL", "SAFE", "RISKY"])
                if filter_status != "ALL":
                    display_df = final_df[final_df["prediction"] == filter_status]
                else:
                    display_df = final_df

                st.dataframe(display_df, use_container_width=True)

                # Export Results to CSV
                csv_buffer = io.StringIO()
                final_df.to_csv(csv_buffer, index=False)
                st.download_button(
                    label="💾 Download Batch Risk Results (CSV)",
                    data=csv_buffer.getvalue(),
                    file_name="credit_risk_batch_results.csv",
                    mime="text/csv",
                    type="primary"
                )

        except Exception as e:
            st.error(f"Error processing CSV file: {e}")


# =========================================================
# TAB 3: Model & Pipeline Overview
# =========================================================
with tab_analytics:
    st.subheader("Machine Learning Model & Feature Architecture")
    
    st.markdown("""
    ### 🔬 How the Model Works
    This Credit Risk Assessment application utilizes a **Random Forest Classifier** trained on historical credit loan datasets (~32,500 records). 
    The system predicts the risk of loan default (`loan_status`: 0 = Safe, 1 = Default Risk).

    ---

    ### 🛠️ Feature Preprocessing Pipeline
    1. **Missing Value Imputation**:
       - `person_emp_length` (Employment length): Missing values filled using training set median (`4.0` years). Missing indicator created.
       - `loan_int_rate` (Interest rate): Missing values filled using training set median (`10.99%`).
    2. **Log Transformation**:
       - `person_income`: Transformed using `np.log1p()` to handle heavy right-skewness in annual income distributions.
    3. **Categorical Encoding**:
       - `person_home_ownership`, `loan_intent`, `loan_grade`, `cb_person_default_on_file` are processed via **OneHotEncoder**.
    4. **Numerical Feature Scaling**:
       - Age, employment length, loan amount, interest rate, credit history length are normalized using **StandardScaler**.

    ---

    ### 📋 Input Features Reference Table
    """)

    feature_table = pd.DataFrame([
        {"Feature": "person_age", "Type": "Numeric", "Description": "Applicant age in years"},
        {"Feature": "person_income", "Type": "Numeric", "Description": "Annual income in USD (Log transformed)"},
        {"Feature": "person_home_ownership", "Type": "Categorical", "Description": "RENT, OWN, MORTGAGE, or OTHER"},
        {"Feature": "person_emp_length", "Type": "Numeric", "Description": "Years of employment history"},
        {"Feature": "loan_intent", "Type": "Categorical", "Description": "Purpose of loan (Personal, Medical, Venture, etc.)"},
        {"Feature": "loan_grade", "Type": "Categorical", "Description": "Assigned loan risk grade (A to G)"},
        {"Feature": "loan_amnt", "Type": "Numeric", "Description": "Total requested loan amount ($)"},
        {"Feature": "loan_int_rate", "Type": "Numeric", "Description": "Loan interest rate (%)"},
        {"Feature": "loan_percent_income", "Type": "Numeric", "Description": "Ratio of loan amount to annual income"},
        {"Feature": "cb_person_default_on_file", "Type": "Categorical", "Description": "Historical credit default record (Y / N)"},
        {"Feature": "cb_person_cred_hist_length", "Type": "Numeric", "Description": "Credit history length in years"}
    ])

    st.table(feature_table)
