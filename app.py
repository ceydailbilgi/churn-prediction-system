import json
import os

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Customer Churn Predictor", layout="wide")
st.title("📊 Customer Churn Prediction Dashboard")
st.caption("XGBoost model tuned with Optuna · data prepared with SQL (JOIN / GROUP BY)")


@st.cache_resource
def load_model():
    return joblib.load("churn_model.pkl") if os.path.exists("churn_model.pkl") else None


def load_json(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


model = load_model()
metrics = load_json("metrics.json")

# ---- Sidebar: customer input ----
st.sidebar.header("Customer profile")
tenure = st.sidebar.slider("Tenure (months)", 1, 72, 12)
contract = st.sidebar.selectbox("Contract type", ["Monthly", "OneYear", "TwoYear"])
monthly_charges = st.sidebar.number_input("Monthly charges ($)", min_value=15.0, max_value=150.0, value=65.0)
internet = st.sidebar.selectbox("Internet service", ["DSL", "Fiber", "No"])
tech_support = st.sidebar.checkbox("Has tech support")
tickets = st.sidebar.slider("Total support tickets", 0, 10, 2)
res_time = st.sidebar.number_input("Avg. resolution time (hours)", min_value=0.0, max_value=72.0, value=12.0)

input_df = pd.DataFrame([{
    "tenure_months": tenure,
    "monthly_charges": monthly_charges,
    "total_charges": tenure * monthly_charges,
    "tech_support": int(tech_support),
    "total_support_tickets": tickets,
    "avg_resolution_time": res_time,
    "contract_type": contract,
    "internet_service": internet,
}])

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📈 Churn rate by contract type (training data)")
    if os.path.exists("data_summary.csv"):
        summary = pd.read_csv("data_summary.csv")
        fig = px.bar(summary, x="contract_type", y="churn_rate_pct", color="contract_type",
                     hover_data=["customers"],
                     labels={"contract_type": "Contract type", "churn_rate_pct": "Churn rate (%)"})
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("Run `python train_model.py` first to generate the data summary.")

    if metrics:
        st.subheader("🧪 Model performance (held-out test set)")
        m1, m2, m3 = st.columns(3)
        m1.metric("ROC-AUC", metrics["test_roc_auc"])
        m2.metric("Accuracy", metrics["test_accuracy"])
        m3.metric("F1", metrics["test_f1"])
        if metrics["data_source"] == "synthetic":
            st.warning("These numbers come from synthetic demo data, not real customers.")

with col2:
    st.subheader("🎯 Live prediction")
    if st.button("Calculate churn risk", width="stretch"):
        if model is None:
            st.warning("`churn_model.pkl` not found. Run `python train_model.py` first.")
        else:
            prob = model.predict_proba(input_df)[0][1]
            st.metric("Churn probability", f"{prob * 100:.1f}%")
            if prob > 0.5:
                st.error("⚠️ **High churn risk.** Consider a retention offer.")
            else:
                st.success("✅ **Low churn risk.**")
