import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="centered"
)

@st.cache_resource
def load_model():
    model         = joblib.load('model/churn_model.pkl')
    scaler        = joblib.load('model/scaler.pkl')
    le_dict       = joblib.load('model/label_encoders.pkl')
    feature_names = joblib.load('model/feature_names.pkl')
    needs_scaling = joblib.load('model/needs_scaling.pkl')
    return model, scaler, le_dict, feature_names, needs_scaling

try:
    model, scaler, le_dict, feature_names, needs_scaling = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error(f"Error loading model: {e}")

st.title("📊 Customer Churn Predictor")
st.markdown("**Predict whether a telecom customer is likely to churn based on their profile.**")
st.markdown("---")

if not model_loaded:
    st.warning("⚠️ Model not found. Please run the notebook first.")
    st.stop()

st.subheader("Enter Customer Details")

col1, col2 = st.columns(2)

with col1:
    gender          = st.selectbox("Gender", ["Male", "Female"])
    senior_citizen  = st.selectbox("Senior Citizen", ["No", "Yes"])
    partner         = st.selectbox("Has Partner", ["Yes", "No"])
    dependents      = st.selectbox("Has Dependents", ["Yes", "No"])
    tenure          = st.slider("Tenure (months)", 0, 72, 12)
    phone_service   = st.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines  = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])

with col2:
    internet_service  = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    online_security   = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
    online_backup     = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
    device_protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
    tech_support      = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
    streaming_tv      = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
    streaming_movies  = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

col3, col4 = st.columns(2)
with col3:
    contract          = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
with col4:
    payment_method  = st.selectbox("Payment Method", [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"
    ])
    monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=65.0, step=0.5)
    total_charges   = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0,
                                       value=float(round(monthly_charges * tenure, 2)), step=1.0)

st.markdown("---")

if st.button("🔍 Predict Churn", use_container_width=True, type="primary"):

    # Build tenure group
    if tenure <= 12:
        tenure_group = '0-12 months'
    elif tenure <= 24:
        tenure_group = '12-24 months'
    elif tenure <= 48:
        tenure_group = '24-48 months'
    else:
        tenure_group = '48-72 months'

    raw = {
        'gender': gender,
        'SeniorCitizen': 1 if senior_citizen == "Yes" else 0,
        'Partner': partner,
        'Dependents': dependents,
        'tenure': tenure,
        'PhoneService': phone_service,
        'MultipleLines': multiple_lines,
        'InternetService': internet_service,
        'OnlineSecurity': online_security,
        'OnlineBackup': online_backup,
        'DeviceProtection': device_protection,
        'TechSupport': tech_support,
        'StreamingTV': streaming_tv,
        'StreamingMovies': streaming_movies,
        'Contract': contract,
        'PaperlessBilling': paperless_billing,
        'PaymentMethod': payment_method,
        'MonthlyCharges': monthly_charges,
        'TotalCharges': total_charges,
        'tenure_group': tenure_group,
        'charges_per_tenure': total_charges / (tenure + 1)
    }

    input_df = pd.DataFrame([raw])

    # Encode categorical columns
    for col, le in le_dict.items():
        if col in input_df.columns and col != 'Churn':
            val = str(input_df[col].iloc[0])
            if val in le.classes_:
                input_df[col] = le.transform([val])[0]
            else:
                input_df[col] = 0

    # Ensure correct column order
    input_df = input_df[feature_names]

    # Scale if model needs it (Logistic Regression)
    if needs_scaling:
        input_array = scaler.transform(input_df)
    else:
        input_array = input_df.values

    prediction  = model.predict(input_array)[0]
    probability = model.predict_proba(input_array)[0][1]

    st.markdown("### Prediction Result")

    if prediction == 1:
        st.error(f"⚠️ **High Churn Risk**  —  Probability: **{probability*100:.1f}%**")
        st.markdown("""
        **Recommended Actions:**
        - Offer a long-term contract discount
        - Provide tech support or loyalty benefits
        - Review monthly charges — consider a plan downgrade offer
        """)
    else:
        st.success(f"✅ **Low Churn Risk**  —  Churn Probability: **{probability*100:.1f}%**")
        st.markdown("This customer is likely to stay. Consider upselling additional services.")

    st.markdown("#### Churn Probability")
    st.progress(float(probability))
    col_a, col_b = st.columns(2)
    col_a.metric("Churn Probability", f"{probability*100:.1f}%")
    col_b.metric("Retention Probability", f"{(1-probability)*100:.1f}%")

st.markdown("---")
st.caption("Built by Kumar Akarsh | DIT University | IBM Certified in Generative AI & Prompt Engineering")
