import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Find saved model and scaler
project_folder = Path(__file__).parent

model_paths = [
    project_folder / "fraud_detection_model.pkl",
    project_folder / "notebooks" / "fraud_detection_model.pkl"
]

scaler_paths = [
    project_folder / "scaler.pkl",
    project_folder / "notebooks" / "scaler.pkl"
]

model_path = next((p for p in model_paths if p.exists()), None)
scaler_path = next((p for p in scaler_paths if p.exists()), None)

# Page title
st.set_page_config(
    page_title="Financial Fraud Detection",
    page_icon="💳"
)

st.title("💳 Financial Fraud Detection System")
st.write("Upload a transaction CSV file to detect potentially fraudulent transactions.")

# Check model files
if model_path is None or scaler_path is None:
    st.error("Model or scaler file not found. Please save the trained model first.")
    st.stop()

# Load model and scaler
model = joblib.load(model_path)
scaler = joblib.load(scaler_path)

# Upload CSV
uploaded_file = st.file_uploader(
    "Upload Transaction CSV",
    type=["csv"]
)

if uploaded_file is not None:

    data = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Transaction Data")
    st.dataframe(data.head())

    if "Class" in data.columns:
        X = data.drop("Class", axis=1)
    else:
        X = data.copy()

    try:
        X_scaled = scaler.transform(X)

        predictions = model.predict(X_scaled)

        data["Prediction"] = predictions

        data["Result"] = data["Prediction"].map({
            0: "Legitimate Transaction",
            1: "Fraudulent Transaction"
        })

        st.subheader("Detection Results")
        st.dataframe(data)

        fraud_count = (predictions == 1).sum()
        legitimate_count = (predictions == 0).sum()

        st.success(f"Legitimate transactions: {legitimate_count}")
        st.error(f"Potentially fraudulent transactions: {fraud_count}")

    except Exception as e:
        st.error(f"Error processing the file: {e}")