"""PAGE 7 - Model evaluation on the untouched HOLDOUT: original (paper nine) vs optimized vs Boruta-10."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import RESULTS_DIR

FO = RESULTS_DIR / "feature_optimization"
st.title("📈 Model Evaluation")
if not (FO / "holdout_metrics.csv").exists():
    st.error("Run `scripts/08_select_and_validate.py` first."); st.stop()
st.warning("Holdout set of the 200k development sample (40,000 customers), evaluated once for the final configuration. "
           "Weighted-voting ensemble (2:1:3). Sampled result.")
ho = pd.read_csv(FO / "holdout_metrics.csv")
labels = {"baseline_9": "Paper nine (original)", "boruta_10": "Boruta 10 (incl. tenure)", "optimized": "Optimized"}
ho["label"] = ho.config.map(labels)
pick = st.multiselect("Compare", list(labels.values()), default=[labels["baseline_9"], labels["optimized"]])
cm_choice = st.selectbox("Confusion matrix for", list(labels.values()), index=2)
mets = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
c = st.columns(len(mets)); o = ho[ho.config == "optimized"].iloc[0]; b = ho[ho.config == "baseline_9"].iloc[0]
for col, m in zip(c, mets):
    col.metric(m.upper().replace("_", "-") + " (optimized)", f"{o[m]:.4f}", f"{o[m] - b[m]:+.4f} vs paper nine", delta_color="off")
st.dataframe(ho[ho.label.isin(pick)][["label", "n_features"] + mets + ["train_seconds", "predict_seconds"]].round(4), hide_index=True, width="stretch")
a, bcol = st.columns(2)
long = ho[ho.label.isin(pick)].melt(id_vars="label", value_vars=mets)
a.plotly_chart(px.bar(long, x="variable", y="value", color="label", barmode="group", title="Original vs optimized (holdout)"), width="stretch")
inv = {v: k for k, v in labels.items()}; r = ho[ho.label == cm_choice].iloc[0]
bcol.plotly_chart(px.imshow([[r.tn, r.fp], [r.fn, r.tp]], text_auto=",", x=["No churn", "Churn"], y=["No churn", "Churn"], color_continuous_scale="Blues",
                            labels=dict(x="Predicted", y="Actual"), title=f"Confusion matrix: {cm_choice}"), width="stretch")
rc, pc = [], []
for lab in pick:
    d = pd.read_parquet(FO / f"holdout_proba_{inv[lab]}.parquet")
    f, t, _ = roc_curve(d.y_true, d.ensemble); p, rr, _ = precision_recall_curve(d.y_true, d.ensemble)
    i = np.linspace(0, len(f) - 1, min(500, len(f))).astype(int); j = np.linspace(0, len(p) - 1, min(500, len(p))).astype(int)
    rc.append(pd.DataFrame({"model": lab, "fpr": f[i], "tpr": t[i]})); pc.append(pd.DataFrame({"model": lab, "recall": rr[j], "precision": p[j]}))
if rc:
    a, bcol = st.columns(2)
    a.plotly_chart(px.line(pd.concat(rc), x="fpr", y="tpr", color="model", title="ROC curves"), width="stretch")
    bcol.plotly_chart(px.line(pd.concat(pc), x="recall", y="precision", color="model", title="Precision-recall curves"), width="stretch")
st.subheader("Feature count, performance and execution time")
scr = pd.read_csv(FO / "screening_summary.csv")
a, bcol = st.columns(2)
a.plotly_chart(px.scatter(scr, x="n_features", y="pr_auc_mean", color="family", hover_name="candidate",
                          title="Feature count vs CV PR-AUC (all screened subsets)"), width="stretch")
t = ho.melt(id_vars="label", value_vars=["train_seconds", "predict_seconds"])
bcol.plotly_chart(px.bar(t, x="label", y="value", color="variable", barmode="group", title="Execution time (full ensemble, holdout run)"), width="stretch")
st.download_button("Download holdout metrics (CSV)", ho.drop(columns="label").to_csv(index=False).encode(), "holdout_metrics.csv")
