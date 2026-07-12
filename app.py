import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(page_title="Loan Eligibility Prediction", page_icon="🏦", layout="centered")

MODEL_PATH = "model/loan_model.pkl"

st.title("🏦 Loan Eligibility Prediction")
st.write(
    "Crixsoft Solution — Data Science Internship Project. "
    "Fill in the applicant details below to check loan approval prediction."
)

if not os.path.exists(MODEL_PATH):
    st.error(
        "Model file not found. Please run all cells of "
        "`Loan_Eligibility_Prediction.ipynb` first to train and save the model."
    )
    st.stop()

pipeline = joblib.load(MODEL_PATH)

with st.form("loan_form"):
    st.subheader("Applicant Details")

    col1, col2 = st.columns(2)
    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        married = st.selectbox("Married", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
        education = st.selectbox("Education", ["Graduate", "Not Graduate"])
        self_employed = st.selectbox("Self Employed", ["Yes", "No"])
        property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

    with col2:
        applicant_income = st.number_input("Applicant Income (monthly)", min_value=0, value=5000, step=100)
        coapplicant_income = st.number_input("Coapplicant Income (monthly)", min_value=0, value=0, step=100)
        loan_amount = st.number_input("Loan Amount (in thousands)", min_value=0, value=120, step=5)
        loan_amount_term = st.selectbox("Loan Amount Term (days)", [360, 180, 120, 84, 60, 300])
        credit_history = st.selectbox("Credit History", ["Good (1.0)", "Bad (0.0)"])

    submitted = st.form_submit_button("Predict Loan Eligibility")

if submitted:
    input_df = pd.DataFrame([{
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_amount_term,
        "Credit_History": 1.0 if "Good" in credit_history else 0.0,
        "Property_Area": property_area,
    }])

    prediction = pipeline.predict(input_df)[0]
    proba = pipeline.predict_proba(input_df)[0]

    st.subheader("Result")
    if prediction == 1:
        st.success(f"✅ Loan Approved (confidence: {proba[1]:.2%})")
    else:
        st.error(f"❌ Loan Not Approved (confidence: {proba[0]:.2%})")

    with st.expander("View input data"):
        st.dataframe(input_df)

st.markdown("---")
st.caption("Built for the Crixsoft Solution Data Science Internship — Loan Eligibility Prediction project.")
