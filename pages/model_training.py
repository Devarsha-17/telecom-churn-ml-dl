"""PAGE 5 - Interactive training on one CV fold of the development set (the holdout is never used here)."""
import sys
import time
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PAPER_SELECTED_9, PROCESSED_DIR, RESULTS_DIR, TARGET
from src.cv import build_folds, eval_subset, split_dev_holdout
import json

FO = RESULTS_DIR / "feature_optimization"
st.title("🛠️ Model Training")
st.caption("Runs a real experiment on fold 1 of the stratified 5-fold split of the 160k-row development set: preprocessing and SMOTE are fitted on "
           "the fold's training part only and the result is measured on its untouched validation part. The holdout is never used on this page.")


@st.cache_resource(show_spinner="Preparing folds (first run only, about 1-2 minutes)...")
def get_fold():
    df = pd.read_parquet(next(PROCESSED_DIR.glob("cleaned_sample_*.parquet")))
    dev = pd.Series(__import__("numpy").load(FO / "dev_idx.npy"))
    X, y = df.drop(columns=TARGET).iloc[dev].reset_index(drop=True), df[TARGET].iloc[dev].reset_index(drop=True)
    return build_folds(X, y, cache=FO / "folds.joblib")[0]


if not (FO / "dev_idx.npy").exists():
    st.error("Run the stage 3 scripts first."); st.stop()
sel = json.loads((FO / "selected_features.json").read_text())
SUBSETS = {"Paper nine (baseline)": PAPER_SELECTED_9, "Boruta 10 (incl. tenure)": PAPER_SELECTED_9 + ["tenure"],
           "Optimized subset": sel["optimized_features"], "Custom": None}
c = st.columns(4)
model = c[0].selectbox("Model", ["Weighted voting ensemble", "XGBoost", "CatBoost", "LightGBM"])
subset = c[1].selectbox("Feature subset", list(SUBSETS))
scaling = c[2].selectbox("Scaling", ["sequential", "standard"], format_func=lambda s: "Robust→Standard→MinMax" if s == "sequential" else "StandardScaler only")
smote = c[3].toggle("SMOTE (training only)", value=True)
feats = SUBSETS[subset] or st.multiselect("Custom features", PAPER_SELECTED_9 + ["tenure"], default=PAPER_SELECTED_9[:3])
st.write("Features:", ", ".join(f"`{f}`" for f in feats))
if "history" not in st.session_state:
    st.session_state.history = []
if st.button("Run experiment", type="primary", disabled=not feats):
    fold = get_fold()
    names = ["xgboost", "catboost", "lightgbm"] if model.startswith("Weighted") else [model.lower()]
    t = time.time(); m, p = eval_subset(fold, feats, names=names, use_smote=smote, scaling=scaling)
    st.session_state.history.append(dict(run=len(st.session_state.history) + 1, model=model, subset=subset, n_features=len(feats), scaling=scaling,
                                         smote=smote, **{k: round(m[k], 4) for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc")},
                                         train_s=m["train_seconds"], predict_s=m["predict_seconds"], tn=m["tn"], fp=m["fp"], fn=m["fn"], tp=m["tp"]))
if st.session_state.history:
    h = pd.DataFrame(st.session_state.history); last = h.iloc[-1]
    c = st.columns(6)
    for col, k in zip(c, ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]):
        col.metric(k.upper().replace("_", "-"), f"{last[k]:.4f}")
    a, b = st.columns(2)
    a.plotly_chart(px.imshow([[last.tn, last.fp], [last.fn, last.tp]], text_auto=",", x=["No churn", "Churn"], y=["No churn", "Churn"],
                             color_continuous_scale="Blues", labels=dict(x="Predicted", y="Actual"), title="Confusion matrix (validation fold)"), width="stretch")
    b.plotly_chart(px.bar(h, x="run", y=["f1", "pr_auc", "roc_auc"], barmode="group", title="All runs this session"), width="stretch")
    st.dataframe(h, hide_index=True, width="stretch")
    st.download_button("Download experiment log (CSV)", h.to_csv(index=False).encode(), "training_experiments.csv")
else:
    st.info("Choose a configuration and press **Run experiment**.")
