"""Entry point: streamlit run app.py"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

st.set_page_config(page_title="Telecom Churn | ML and DL", page_icon="📡", layout="wide")

pages = [
    st.Page("pages/overview.py", title="Project Overview", icon="📡", default=True),
    st.Page("pages/paired_comparison.py", title="ML vs DL", icon="⚖️"),
    st.Page("pages/dataset_analysis.py", title="Dataset Analysis", icon="📊"),
    st.Page("pages/reproduction.py", title="Paper Reproduction", icon="🔁"),
    st.Page("pages/feature_optimization.py", title="Feature Optimization", icon="🧪"),
    st.Page("pages/model_training.py", title="Model Training", icon="🛠️"),
    st.Page("pages/five_fold.py", title="Five-Fold Validation", icon="✅"),
    st.Page("pages/model_evaluation.py", title="Model Evaluation", icon="📈"),
    st.Page("pages/explainable_ai.py", title="Explainable AI", icon="🔍"),
    st.Page("pages/customer_prediction.py", title="Customer Prediction", icon="📞"),
]
st.sidebar.markdown("### Telecom customer churn")
st.sidebar.caption("Expresso dataset · Prediction and evaluation")
st.navigation(pages).run()
