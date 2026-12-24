import json
from pathlib import Path

import numpy as np
import streamlit as st

st.set_page_config(page_title="Bank Customer Churn Predictor", page_icon="🏦", layout="centered")

HERE = Path(__file__).parent
MODEL_FILE = HERE / "churn_model.keras"
SCALER_FILE = HERE / "scaler_params.npz"
COLUMNS_FILE = HERE / "feature_cols.json"

# Outlier fences computed in the notebook (IQR rule, Step 5).
# CreditScore and Age were capped to these values before training.
CREDIT_MIN, CREDIT_MAX = 383, 919
AGE_MIN, AGE_MAX = 14, 62


@st.cache_resource(show_spinner="Loading model...")
def load_artifacts():
    from tensorflow import keras

    model = keras.models.load_model(MODEL_FILE, compile=False)
    params = np.load(SCALER_FILE)
    mean, scale = params["mean"], params["scale"]
    with open(COLUMNS_FILE) as f:
        columns = json.load(f)
    return model, mean, scale, columns


def build_features(inputs: dict, columns: list) -> np.ndarray:
    """Apply the same preprocessing the notebook used, in the saved column order."""
    row = {
        "CreditScore": float(np.clip(inputs["credit_score"], CREDIT_MIN, CREDIT_MAX)),
        "Gender": 1.0 if inputs["gender"] == "Male" else 0.0,  # LabelEncoder: Female=0, Male=1
        "Age": float(np.clip(inputs["age"], AGE_MIN, AGE_MAX)),
        "Tenure": float(inputs["tenure"]),
        "NumOfProducts": float(inputs["num_products"]),
        "HasCrCard": 1.0 if inputs["has_card"] == "Yes" else 0.0,
        "IsActiveMember": 1.0 if inputs["is_active"] == "Yes" else 0.0,
        "EstimatedSalary": float(inputs["salary"]),
        "Balance": float(np.log1p(inputs["balance"])),  # log1p transform from Step 4
        "Geography_Germany": 1.0 if inputs["geography"] == "Germany" else 0.0,
        "Geography_Spain": 1.0 if inputs["geography"] == "Spain" else 0.0,  # France is the baseline
    }
    missing = set(columns) ^ set(row)
    if missing:
        raise ValueError(f"Feature mismatch between app and feature_cols.json: {sorted(missing)}")
    return np.array([[row[c] for c in columns]], dtype="float32")


st.title("🏦 Bank Customer Churn Predictor")
st.caption("Artificial Neural Network (3 hidden layers, tuned with KerasTuner) trained on the Bank Customers dataset.")

missing_files = [p.name for p in (MODEL_FILE, SCALER_FILE, COLUMNS_FILE) if not p.exists()]
if missing_files:
    st.error(
        "Missing files next to app.py: " + ", ".join(missing_files)
        + ". Run the export cell at the end of the notebook and add these files to the repository."
    )
    st.stop()

model, mean, scale, columns = load_artifacts()

with st.sidebar:
    st.header("About the model")
    st.markdown(
        "**Test set results** (2,000 customers)\n\n"
        "- Accuracy: **86.40%**\n"
        "- ROC-AUC: **0.8566**\n"
        "- Churned class: precision **0.78**, recall **0.46**\n\n"
        "**Best KerasTuner settings**\n\n"
        "- 3 hidden layers: 160 (relu), 128 (tanh), 32 (elu)\n"
        "- Dropout: 0.3 / 0.4 / 0.3\n"
        "- Optimizer: RMSprop, learning rate 0.01\n"
        "- Loss: binary crossentropy"
    )
    st.info(
        "Recall for churners is 0.51, so about half of the customers who really leave "
        "are not flagged at the default 0.5 threshold."
    )
    threshold = st.slider("Decision threshold", 0.10, 0.90, 0.50, 0.05,
                          help="Lower it to flag more customers as likely to churn (more false alarms).")

with st.form("customer_form"):
    c1, c2 = st.columns(2)
    with c1:
        geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
        gender = st.selectbox("Gender", ["Female", "Male"])
        age = st.number_input("Age", min_value=18, max_value=100, value=40, step=1)
        tenure = st.number_input("Tenure (years with bank)", min_value=0, max_value=10, value=5, step=1)
        credit_score = st.number_input("Credit score", min_value=300, max_value=900, value=650, step=1)
    with c2:
        balance = st.number_input("Account balance", min_value=0.0, value=60000.0, step=1000.0)
        salary = st.number_input("Estimated salary", min_value=0.0, value=100000.0, step=1000.0)
        num_products = st.number_input("Number of products", min_value=1, max_value=4, value=1, step=1)
        has_card = st.selectbox("Has credit card?", ["Yes", "No"])
        is_active = st.selectbox("Active member?", ["Yes", "No"])
    submitted = st.form_submit_button("Predict churn", type="primary", use_container_width=True)

if submitted:
    inputs = dict(
        geography=geography, gender=gender, age=age, tenure=tenure, credit_score=credit_score,
        balance=balance, salary=salary, num_products=num_products, has_card=has_card, is_active=is_active,
    )
    x = build_features(inputs, columns)
    x_scaled = (x - mean) / scale
    prob = float(model.predict(x_scaled, verbose=0)[0][0])

    st.subheader("Result")
    st.progress(min(max(prob, 0.0), 1.0))
    m1, m2 = st.columns(2)
    m1.metric("Churn probability", f"{prob * 100:.1f}%")
    m2.metric("Threshold", f"{threshold:.2f}")

    if prob >= threshold:
        st.error("This customer is likely to churn.")
    else:
        st.success("This customer is likely to stay.")

    if age > AGE_MAX or credit_score > CREDIT_MAX:
        st.caption(
            f"Note: during training, Age was capped at {AGE_MAX} and CreditScore at {CREDIT_MAX}, "
            "so larger values are treated as those caps."
        )
