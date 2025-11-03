import streamlit as st
import pandas as pd
import joblib
import os
import warnings

# Optionally suppress the warning (if you’re confident inputs are correct)
warnings.filterwarnings("ignore", message="X does not have valid feature names")

st.title("🔐 AI‑Based Intrusion Detection System")

# Paths to your saved artifacts (adjust as needed)
MODEL_PATH    = "models/rf_model.pkl"
ENCODERS_PATH = "models/encoders.pkl"
SCALER_PATH   = "models/scaler.pkl"

# Load model and preprocessing objects
if not os.path.exists(MODEL_PATH):
    st.error(f"Model file not found at: {MODEL_PATH}")
    st.stop()
if not os.path.exists(ENCODERS_PATH):
    st.error(f"Encoders file not found at: {ENCODERS_PATH}")
    st.stop()
if not os.path.exists(SCALER_PATH):
    st.error(f"Scaler file not found at: {SCALER_PATH}")
    st.stop()

model    = joblib.load(MODEL_PATH)
encoders = joblib.load(ENCODERS_PATH)
scaler   = joblib.load(SCALER_PATH)

uploaded_file = st.file_uploader("Upload a CSV file with network traffic data", type="csv")
if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"Error reading CSV file: {e}")
        st.stop()

    st.write("📄 Uploaded Data Sample:")
    st.dataframe(df.head())

    # Determine expected feature names & order
    if hasattr(scaler, "feature_names_in_"):
        expected_features = list(scaler.feature_names_in_)
    else:
        st.warning("Scaler does not have `feature_names_in_`. Using all columns from uploaded file.")
        expected_features = list(df.columns)

    st.write(f"ℹ️ Expected number of columns for model input: **{len(expected_features)}**")
    st.write(f"ℹ️ Number of columns you uploaded: **{len(df.columns)}**")

    # Add missing columns with default zeros if needed
    for col in expected_features:
        if col not in df.columns:
            df[col] = 0

    # Drop extra columns in uploaded CSV that are not expected
    df = df[expected_features]

    # Encode categorical features
    for col, encoder in encoders.items():
        if col in df.columns:
            try:
                df[col] = encoder.transform(df[col].astype(str))
            except Exception as e:
                st.warning(f"Could not encode column `{col}`: {e}")

    # Now scale
    try:
        X_scaled = scaler.transform(df)
    except Exception as e:
        st.error(f"Error during scaling: {e}")
        st.stop()

    # Predict
    try:
        preds = model.predict(X_scaled)
    except Exception as e:
        st.error(f"Error during prediction: {e}")
        st.stop()

    # Map predictions to human‑readable labels (adjust mapping for your model)
    df["Prediction"] = ["Attack" if p == 1 else "Normal" for p in preds]

    st.write("🧠 Prediction Results:")
    st.dataframe(df.head())

    # Provide download
    csv = df.to_csv(index=False).encode("utf‑8")
    st.download_button(
        "📥 Download Results",
        data = csv,
        file_name = "prediction_results.csv",
        mime = "text/csv"
    )
