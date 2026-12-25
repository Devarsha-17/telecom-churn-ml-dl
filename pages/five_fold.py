"""PAGE 6 - Stratified 5-fold validation (development set)."""
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import RESULTS_DIR

FO = RESULTS_DIR / "feature_optimization"
st.title("✅ Five-Fold Validation")
if not (FO / "ensemble_cv_folds.csv").exists():
    st.error("Run `scripts/08_select_and_validate.py` first."); st.stop()
st.warning("Stratified 5-fold CV on the 160k-row development set (sample). Identical folds for every configuration; preprocessing, importance "
           "ranking and SMOTE are re-fitted inside each training fold. Full 2:1:3 ensemble.")
cv = pd.read_csv(FO / "ensemble_cv_folds.csv"); summ = pd.read_csv(FO / "ensemble_cv_summary.csv")
mets = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
configs = st.multiselect("Configurations", list(cv.config.unique()), default=["baseline_9", "optimized"])
metric = st.selectbox("Metric", mets + ["train_seconds", "predict_seconds"], index=3)
d = cv[cv.config.isin(configs)]
a, b = st.columns(2)
a.plotly_chart(px.line(d, x="fold", y=metric, color="config", markers=True, title=f"{metric} per fold"), width="stretch")
m = d.groupby("config")[metric].agg(["mean", "std"]).reset_index()
b.plotly_chart(px.bar(m, x="config", y="mean", error_y="std", title=f"{metric}: mean ± sd over 5 folds"), width="stretch")
st.subheader("Mean and standard deviation across folds")
cols = ["config", "n_features"] + [f"{x}_{s}" for x in mets for s in ("mean", "std")] + ["train_seconds_mean", "predict_seconds_mean"]
st.dataframe(summ[summ.config.isin(configs)][cols].round(4), hide_index=True, width="stretch")
st.subheader("Individual fold results")
st.dataframe(d[["config", "fold", "n_features", "scaling", "smote"] + mets + ["train_seconds", "predict_seconds"]].round(4), hide_index=True, width="stretch")
st.subheader("Scaling and SMOTE comparison")
ab = summ[summ.config.str.contains(r"\||^baseline_9$|^optimized$", regex=True)].copy()
ab["subset"] = ab.config.str.split(" \\| ").str[0]; ab["variant"] = ab.config.str.split(" \\| ").str[1].fillna("sequential scaling + SMOTE (default)")
st.dataframe(ab[["subset", "variant", "accuracy_mean", "precision_mean", "recall_mean", "f1_mean", "roc_auc_mean", "pr_auc_mean"]].round(4), hide_index=True, width="stretch")
st.caption("SMOTE moves the precision/recall balance (more recall, less precision) but not PR-AUC/ROC-AUC. Scaling makes no meaningful difference for tree models.")
st.download_button("Download fold results (CSV)", cv.to_csv(index=False).encode(), "five_fold_results.csv")
