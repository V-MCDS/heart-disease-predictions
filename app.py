import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load trained model
model = joblib.load("model.pkl")

# Threshold (recall-optimized)
threshold = 0.3

st.set_page_config(page_title="Heart Disease Predictor", layout="wide")

st.title("❤️ Heart Disease Prediction Dashboard")
st.markdown("### Recall-Optimized Clinical Screening Tool")
st.write("This tool prioritizes **detecting all potential heart disease cases** (high recall).")

# ---------------------------
# USER INPUT SECTION
# ---------------------------
st.sidebar.header("Patient Information")

age = st.sidebar.slider("Age", 20, 80, 50)
sex = st.sidebar.selectbox("Sex", ["Male", "Female"])
cp = st.sidebar.selectbox("Chest Pain Type", [0, 1, 2, 3])
trestbps = st.sidebar.slider("Resting Blood Pressure", 90, 200, 130)
chol = st.sidebar.slider("Cholesterol", 100, 400, 240)
fbs = st.sidebar.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])
restecg = st.sidebar.selectbox("Resting ECG", [0, 1, 2])
thalach = st.sidebar.slider("Max Heart Rate", 70, 210, 150)
exang = st.sidebar.selectbox("Exercise Induced Angina", [0, 1])
oldpeak = st.sidebar.slider("ST Depression", 0.0, 6.0, 1.0)
slope = st.sidebar.selectbox("Slope", [0, 1, 2])
ca = st.sidebar.selectbox("Number of Major Vessels", [0, 1, 2, 3])
thal = st.sidebar.selectbox("Thalassemia", [0, 1, 2, 3])

# Convert inputs to model format
sex_val = "1" if sex == "Female" else "0"

input_data = pd.DataFrame([{
    'age': age,
    'sex': sex_val,
    'cp': str(cp),
    'trestbps': trestbps,
    'chol': chol,
    'fbs': str(fbs),
    'restecg': str(restecg),
    'thalach': thalach,
    'exang': str(exang),
    'oldpeak': oldpeak,
    'slope': str(slope),
    'ca': str(ca),
    'thal': str(thal)
}])

# ---------------------------
# PREDICTION
# ---------------------------
if st.button("Predict Risk"):

    prob = model.predict_proba(input_data)[:, 1][0]
    prediction = int(prob >= threshold)

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("⚠️ High Risk of Heart Disease Detected")
    else:
        st.success("✅ Low Risk of Heart Disease")

    st.metric("Probability of Disease", f"{prob:.2f}")

    # Interpretation
    st.markdown("### Clinical Interpretation")
    if prob > 0.7:
        st.write("🔴 Very high risk — immediate medical attention recommended.")
    elif prob > 0.4:
        st.write("🟠 Moderate risk — further clinical evaluation advised.")
    else:
        st.write("🟢 Low risk — routine monitoring sufficient.")

# ---------------------------
# FOOTER
# ---------------------------
st.markdown("---")
st.write("Model optimized for **high recall** to minimize missed diagnoses.")