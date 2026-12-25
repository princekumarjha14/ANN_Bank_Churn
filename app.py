import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Bank Churn Predictor", page_icon="🏦", layout="wide")

HERE = Path(__file__).parent
MODEL_FILE = HERE / "churn_model.keras"
SCALER_FILE = HERE / "scaler_params.npz"
COLUMNS_FILE = HERE / "feature_cols.json"

# Outlier fences from the notebook (IQR rule). CreditScore and Age were capped before training.
CREDIT_MIN, CREDIT_MAX = 383, 919
AGE_MIN, AGE_MAX = 14, 62

# Results from the notebook (2,000-customer test set).
RESULTS = pd.DataFrame(
    {
        "Model": ["Manual ANN", "KerasTuner ANN (deployed)"],
        "Accuracy": [86.35, 86.40],
        "Precision": [75.38, 78.24],
        "Recall": [48.89, 45.95],
        "F1": [59.31, 57.89],
        "ROC-AUC": [85.47, 85.66],
    }
)

PROFILES = {
    "Custom": None,
    "Young, active, one product": dict(geography="France", gender="Female", age=29, tenure=4, credit_score=700,
                                       balance=40000.0, salary=70000.0, num_products=1, has_card="Yes", is_active="Yes"),
    "Mid-age, inactive, German": dict(geography="Germany", gender="Female", age=52, tenure=3, credit_score=600,
                                      balance=120000.0, salary=90000.0, num_products=1, has_card="Yes", is_active="No"),
    "Loyal, multi-product": dict(geography="Spain", gender="Male", age=38, tenure=9, credit_score=720,
                                 balance=30000.0, salary=110000.0, num_products=2, has_card="Yes", is_active="Yes"),
    "Three products": dict(geography="France", gender="Male", age=45, tenure=6, credit_score=640,
                           balance=80000.0, salary=95000.0, num_products=3, has_card="No", is_active="No"),
}

FEATURE_GROUPS = {
    "Credit score": ["CreditScore"],
    "Gender": ["Gender"],
    "Age": ["Age"],
    "Tenure": ["Tenure"],
    "Products": ["NumOfProducts"],
    "Credit card": ["HasCrCard"],
    "Active member": ["IsActiveMember"],
    "Salary": ["EstimatedSalary"],
    "Balance": ["Balance"],
    "Geography": ["Geography_Germany", "Geography_Spain"],
}

st.markdown(
    """
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.hero {background: linear-gradient(120deg,#0f2a4a 0%,#1f5f8b 100%); color: white; padding: 1.4rem 1.6rem;
       border-radius: 14px; margin-bottom: 1rem;}
.hero h1 {color: white; margin: 0; font-size: 1.9rem;}
.hero p {margin: .3rem 0 0 0; opacity: .9;}
.pill {display:inline-block; padding:.25rem .8rem; border-radius:999px; font-weight:600; font-size:.9rem;}
.low {background:#d9f2e3; color:#116b3a;} .mid {background:#fff1cc; color:#8a5a00;} .high {background:#fbd9d9; color:#9b1c1c;}
</style>
""",
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="hero"><h1>🏦 Bank Customer Churn Predictor</h1>'
    "<p>Artificial neural network tuned with KerasTuner. Enter a customer, see the churn risk and what pushes it up or down.</p></div>",
    unsafe_allow_html=True,
)

missing_files = [p.name for p in (MODEL_FILE, SCALER_FILE, COLUMNS_FILE) if not p.exists()]
if missing_files:
    st.error("Missing files next to app.py: " + ", ".join(missing_files))
    st.stop()


@st.cache_resource(show_spinner="Loading model...")
def load_artifacts():
    from tensorflow import keras

    model = keras.models.load_model(MODEL_FILE, compile=False)
    params = np.load(SCALER_FILE)
    with open(COLUMNS_FILE) as f:
        columns = json.load(f)
    return model, params["mean"], params["scale"], columns


model, mean, scale, columns = load_artifacts()


def row_from_inputs(d: dict) -> dict:
    return {
        "CreditScore": float(np.clip(d["credit_score"], CREDIT_MIN, CREDIT_MAX)),
        "Gender": 1.0 if d["gender"] == "Male" else 0.0,
        "Age": float(np.clip(d["age"], AGE_MIN, AGE_MAX)),
        "Tenure": float(d["tenure"]),
        "NumOfProducts": float(d["num_products"]),
        "HasCrCard": 1.0 if d["has_card"] == "Yes" else 0.0,
        "IsActiveMember": 1.0 if d["is_active"] == "Yes" else 0.0,
        "EstimatedSalary": float(d["salary"]),
        "Balance": float(np.log1p(d["balance"])),
        "Geography_Germany": 1.0 if d["geography"] == "Germany" else 0.0,
        "Geography_Spain": 1.0 if d["geography"] == "Spain" else 0.0,
    }


def to_matrix(rows: list) -> np.ndarray:
    assert set(columns) == set(rows[0]), "Feature mismatch with feature_cols.json"
    return np.array([[r[c] for c in columns] for r in rows], dtype="float32")


def predict_rows(rows: list) -> np.ndarray:
    x = (to_matrix(rows) - mean) / scale
    return model.predict(x, verbose=0).reshape(-1)


def explain(row: dict) -> pd.DataFrame:
    """Replace one feature at a time with the training average (scaled value 0) and see how the probability moves."""
    x = (to_matrix([row]) - mean) / scale
    base = float(model.predict(x, verbose=0)[0][0])
    variants = []
    for cols in FEATURE_GROUPS.values():
        v = x.copy()
        for c in cols:
            v[0, columns.index(c)] = 0.0
        variants.append(v[0])
    probs = model.predict(np.array(variants, dtype="float32"), verbose=0).reshape(-1)
    out = pd.DataFrame({"Feature": list(FEATURE_GROUPS), "Effect": base - probs})
    return out.sort_values("Effect", key=abs, ascending=True)


def gauge(prob: float, threshold: float) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            number={"suffix": "%", "font": {"size": 44}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#1f2937", "thickness": 0.25},
                "steps": [
                    {"range": [0, 30], "color": "#bfe8cf"},
                    {"range": [30, 60], "color": "#ffe9a8"},
                    {"range": [60, 100], "color": "#f6b8b8"},
                ],
                "threshold": {"line": {"color": "#2563eb", "width": 4}, "thickness": 0.8, "value": threshold * 100},
            },
        )
    )
    fig.update_layout(height=260, margin=dict(l=20, r=20, t=20, b=10))
    return fig


with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Decision threshold", 0.10, 0.90, 0.50, 0.05,
                          help="Customers at or above this probability are flagged as likely to churn. Lowering it catches more churners but raises false alarms.")
    st.caption("The blue line on the gauge shows this threshold.")
    st.divider()
    st.markdown("**Deployed model**: KerasTuner ANN")
    st.markdown(
        "- Test accuracy **86.40%**\n- ROC-AUC **0.8566**\n- Churners: precision **0.78**, recall **0.46**"
    )
    st.caption("At a 0.5 threshold the model misses more than half of real churners. Lower the threshold to catch more of them.")

tab_pred, tab_batch, tab_perf, tab_about = st.tabs(["Predict", "Batch scoring", "Model performance", "How it works"])

# ---------------------------------------------------------------- Predict
with tab_pred:
    choice = st.selectbox("Start from an example profile", list(PROFILES), help="Example inputs for trying the app. They are made-up customers, not rows from the dataset.")
    p = PROFILES[choice] or dict(geography="France", gender="Female", age=40, tenure=5, credit_score=650,
                                 balance=60000.0, salary=100000.0, num_products=1, has_card="Yes", is_active="Yes")
    left, right = st.columns([1, 1.15], gap="large")
    with left:
        with st.form("customer_form"):
            c1, c2 = st.columns(2)
            geography = c1.selectbox("Geography", ["France", "Germany", "Spain"], index=["France", "Germany", "Spain"].index(p["geography"]))
            gender = c2.selectbox("Gender", ["Female", "Male"], index=["Female", "Male"].index(p["gender"]))
            age = c1.number_input("Age", 18, 100, int(p["age"]))
            tenure = c2.number_input("Tenure (years)", 0, 10, int(p["tenure"]))
            credit_score = c1.number_input("Credit score", 300, 900, int(p["credit_score"]))
            num_products = c2.number_input("Number of products", 1, 4, int(p["num_products"]))
            balance = c1.number_input("Account balance", 0.0, value=float(p["balance"]), step=1000.0)
            salary = c2.number_input("Estimated salary", 0.0, value=float(p["salary"]), step=1000.0)
            has_card = c1.selectbox("Has credit card?", ["Yes", "No"], index=["Yes", "No"].index(p["has_card"]))
            is_active = c2.selectbox("Active member?", ["Yes", "No"], index=["Yes", "No"].index(p["is_active"]))
            go_btn = st.form_submit_button("Predict churn", type="primary", width="stretch")

    if go_btn:
        st.session_state["last"] = dict(geography=geography, gender=gender, age=age, tenure=tenure,
                                        credit_score=credit_score, balance=balance, salary=salary,
                                        num_products=num_products, has_card=has_card, is_active=is_active)

    with right:
        if "last" not in st.session_state:
            st.info("Fill in the customer details and press **Predict churn**.")
        else:
            d = st.session_state["last"]
            row = row_from_inputs(d)
            prob = float(predict_rows([row])[0])
            st.plotly_chart(gauge(prob, threshold), width="stretch")
            band, css = ("Low risk", "low") if prob < 0.3 else (("Medium risk", "mid") if prob < 0.6 else ("High risk", "high"))
            verdict = "likely to churn" if prob >= threshold else "likely to stay"
            st.markdown(f'<span class="pill {css}">{band}</span> &nbsp; At threshold {threshold:.2f} this customer is **{verdict}**.',
                        unsafe_allow_html=True)
            if d["age"] > AGE_MAX or d["credit_score"] > CREDIT_MAX:
                st.caption(f"Training capped Age at {AGE_MAX} and CreditScore at {CREDIT_MAX}, so larger values are treated as those caps.")

    if "last" in st.session_state:
        d = st.session_state["last"]
        row = row_from_inputs(d)
        st.subheader("What moves this prediction")
        eff = explain(row)
        fig = go.Figure(go.Bar(
            x=eff["Effect"] * 100, y=eff["Feature"], orientation="h",
            marker_color=["#dc2626" if v > 0 else "#16a34a" for v in eff["Effect"]],
        ))
        fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10),
                          xaxis_title="Change in churn probability (percentage points)")
        e1, e2 = st.columns([1.4, 1])
        e1.plotly_chart(fig, width="stretch")
        e2.markdown(
            "Each bar shows how much the probability would drop (red) or rise (green) if that one detail "
            "were replaced by the average training customer.\n\n"
            "Red bars are the details pushing this customer toward churn. Green bars push toward staying.\n\n"
            "This is a one-feature-at-a-time check, so it is a guide and not an exact attribution."
        )

        st.subheader("Churn probability by age and number of products")
        ages = list(range(18, 71, 2))
        fig2 = go.Figure()
        for n in (1, 2, 3, 4):
            rows = [row_from_inputs({**d, "age": a, "num_products": n}) for a in ages]
            fig2.add_trace(go.Scatter(x=ages, y=predict_rows(rows) * 100, mode="lines", name=f"{n} product(s)"))
        fig2.add_hline(y=threshold * 100, line_dash="dot", line_color="#2563eb")
        fig2.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10),
                           xaxis_title="Age", yaxis_title="Churn probability (%)", legend_title="Other details as entered")
        st.plotly_chart(fig2, width="stretch")

# ---------------------------------------------------------------- Batch
with tab_batch:
    st.markdown("Score many customers at once. Upload a CSV with these columns:")
    template = pd.DataFrame([{**{"Geography": "France", "Gender": "Female", "Age": 40, "Tenure": 5, "CreditScore": 650,
                                  "Balance": 60000, "EstimatedSalary": 100000, "NumOfProducts": 1, "HasCrCard": 1, "IsActiveMember": 1}}])
    st.dataframe(template, hide_index=True, width="stretch")
    st.download_button("Download CSV template", template.to_csv(index=False), "churn_template.csv", "text/csv")
    up = st.file_uploader("Customer CSV", type=["csv"])
    if up is not None:
        try:
            df = pd.read_csv(up)
            need = set(template.columns)
            if not need.issubset(df.columns):
                st.error("Missing columns: " + ", ".join(sorted(need - set(df.columns))))
            elif len(df) > 5000:
                st.error("Please upload 5,000 rows or fewer.")
            else:
                rows = [row_from_inputs(dict(
                    geography=r.Geography, gender=r.Gender, age=r.Age, tenure=r.Tenure, credit_score=r.CreditScore,
                    balance=r.Balance, salary=r.EstimatedSalary, num_products=r.NumOfProducts,
                    has_card="Yes" if r.HasCrCard else "No", is_active="Yes" if r.IsActiveMember else "No"))
                    for r in df.itertuples()]
                probs = predict_rows(rows)
                out = df.copy()
                out["ChurnProbability"] = np.round(probs, 4)
                out["Flagged"] = np.where(probs >= threshold, "Likely to churn", "Likely to stay")
                a, b, c = st.columns(3)
                a.metric("Customers scored", len(out))
                b.metric("Flagged as likely to churn", int((probs >= threshold).sum()))
                c.metric("Average churn probability", f"{probs.mean() * 100:.1f}%")
                hist = go.Figure(go.Histogram(x=probs * 100, nbinsx=20, marker_color="#1f5f8b"))
                hist.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Churn probability (%)", yaxis_title="Customers")
                st.plotly_chart(hist, width="stretch")
                st.dataframe(out.sort_values("ChurnProbability", ascending=False), width="stretch", hide_index=True)
                st.download_button("Download scored CSV", out.to_csv(index=False), "churn_scored.csv", "text/csv")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not read that file: {exc}")

# ---------------------------------------------------------------- Performance
with tab_perf:
    st.subheader("Test set results (2,000 customers)")
    st.dataframe(RESULTS.style.format({c: "{:.2f}" for c in RESULTS.columns[1:]}), hide_index=True, width="stretch")
    metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    fig = go.Figure()
    for i, name in enumerate(RESULTS["Model"]):
        fig.add_trace(go.Bar(name=name, x=metrics, y=[RESULTS.loc[i, m] for m in metrics],
                             marker_color=["#94a3b8", "#1f5f8b"][i]))
    fig.update_layout(barmode="group", height=360, yaxis_title="Score (%)", margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")
    st.markdown(
        "The tuned model is slightly better on accuracy, precision and ROC-AUC. It is slightly worse on recall and F1. "
        "The differences are small, so KerasTuner did not change the model much on this dataset."
    )
    st.info("Precision, recall and F1 are for the churned class. Recall below 0.5 means over half of real churners are not flagged at a 0.5 threshold.")

# ---------------------------------------------------------------- About
with tab_about:
    st.subheader("How the prediction is made")
    st.markdown(
        """
1. The ten inputs are turned into the eleven features the network was trained on (Gender as 0/1, Geography as two dummy columns with France as the base, Balance with `log1p`).
2. Age and credit score are capped at the training limits.
3. All features are standardised with the mean and standard deviation saved from training.
4. A feed-forward neural network with a sigmoid output returns the probability of churn.
5. The decision threshold in the sidebar turns that probability into a yes or no.
"""
    )
    st.subheader("Training setup")
    st.markdown(
        "- Dataset: Bank Customers (10,000 rows), 80/20 train/test split\n"
        "- Two models compared: a hand-built ANN and one tuned with KerasTuner RandomSearch (15 trials)\n"
        "- Loss: binary cross-entropy; early stopping and learning-rate reduction used during training"
    )
    st.caption("Built by Prince Kumar Jha, IIT Roorkee Data Science Programme. For learning and demonstration, not for real lending or retention decisions.")
