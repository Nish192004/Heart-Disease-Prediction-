import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide",
)

@st.cache_resource
def load_artifacts():
    model = joblib.load("KNN_heart.pkl")
    scaler = joblib.load("scaler.pkl")
    columns = joblib.load("columns.pkl")
    return model, scaler, columns

try:
    model, scaler, model_columns = load_artifacts()
except Exception:
    st.error("Model files are missing.")
    st.write("Keep these files in the same folder as app.py:")
    st.code("KNN_heart.pkl\nscaler.pkl\ncolumns.pkl")
    st.stop()

st.markdown(
    "<h1 style='text-align:center;'>❤️ Heart Disease Prediction</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='text-align:center;color:#667085;'>KNN machine-learning demo based on your HeartdiseaseFinal.ipynb</p>",
    unsafe_allow_html=True,
)

#st.warning(
 #   "This is an educational machine-learning demo, not a medical diagnosis. "
 #   "Please consult a qualified healthcare professional for medical decisions."
#)

with st.sidebar:
    st.header("Model")
    st.write("Algorithm: K-Nearest Neighbors (KNN)")
    st.write("Target: HeartDisease")
    st.divider()
    st.caption("Input features used by the saved model")
    st.code("\n".join(model_columns))

st.subheader("Patient Information")

with st.form("prediction_form"):
    c1, c2, c3 = st.columns(3)

    with c1:
        age = st.number_input("Age", 1, 120, 50, 1)
        sex = st.selectbox("Sex", ["F", "M"])
        resting_bp = st.number_input("Resting BP", 0, 250, 130, 1)
        cholesterol = st.number_input("Cholesterol", 0, 700, 200, 1)

    with c2:
        chest_pain = st.selectbox(
            "Chest Pain Type", ["ASY", "ATA", "NAP", "TA"]
        )
        fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])
        resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
        max_hr = st.number_input("Maximum Heart Rate", 40, 250, 140, 1)

    with c3:
        exercise_angina = st.selectbox("Exercise Angina", ["N", "Y"])
        oldpeak = st.number_input(
            "Oldpeak", min_value=-5.0, max_value=10.0,
            value=0.0, step=0.1, format="%.1f"
        )
        st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

    submitted = st.form_submit_button(
        "🔍 Predict",
        use_container_width=True
    )

def prepare_input():
    raw = pd.DataFrame({
        "Age": [age],
        "Sex": [sex],
        "ChestPainType": [chest_pain],
        "RestingBP": [resting_bp],
        "Cholesterol": [cholesterol],
        "FastingBS": [fasting_bs],
        "RestingECG": [resting_ecg],
        "MaxHR": [max_hr],
        "ExerciseAngina": [exercise_angina],
        "Oldpeak": [oldpeak],
        "ST_Slope": [st_slope],
    })

    # Same encoding used in the notebook:
    # pd.get_dummies(df, drop_first=True)
    encoded = pd.get_dummies(raw, drop_first=True)

    # Force exact same feature order as training.
    encoded = encoded.reindex(columns=model_columns, fill_value=0)

    return encoded.astype(int)

if submitted:
    try:
        X_input = prepare_input()
        X_scaled = scaler.transform(X_input)
        prediction = int(model.predict(X_scaled)[0])

        st.divider()
        st.subheader("Prediction")

        if prediction == 1:
            st.error("⚠️ Model prediction: HeartDisease = YES")
        else:
            st.success("✅ Model prediction: HeartDisease = NO")

        if hasattr(model, "predict_proba"):
            prob = float(model.predict_proba(X_scaled)[0][1])
            st.metric("Predicted probability of class 1", f"{prob:.1%}")

        with st.expander("Show processed model input"):
            st.dataframe(X_input, use_container_width=True)

    except Exception as e:
        st.error(f"Prediction failed: {e}")

st.divider()
st.caption(
    "Pipeline: get_dummies(drop_first=True) → saved StandardScaler → saved KNN model."
)