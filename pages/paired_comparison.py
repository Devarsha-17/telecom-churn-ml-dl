"""Evaluation and same-input prediction using the saved ML ensemble and deep MLP."""
import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

from src.config import TENURE_ORDER
from src.evidence import corpus, retrieve, select_excerpts
from src.explain import RAW_COLUMNS, load_pipeline
from src.paired import DATA, DL, DL_FILE, ML, QUALITY, RUN, predict_pair


@st.cache_resource
def load_network(stamp):
    return joblib.load(DL_FILE)


@st.cache_data
def read_run(stamp):
    return (pd.read_csv(RUN / "metrics.csv"), pd.read_parquet(RUN / "cases.parquet"),
            pd.read_csv(RUN / "paired_intervals.csv"))


@st.cache_data
def sample():
    return pd.read_parquet(DATA)


st.title("ML vs DL")
st.caption("Expresso customer churn · 200,000-row sample · Positive class = churn")
if not (RUN / "run.json").exists() or not DL_FILE.exists():
    st.error("Build the comparison with python scripts/build_comparison.py.")
    st.stop()
metrics, cases, intervals = read_run((RUN / "run.json").stat().st_mtime_ns)
mode = st.radio("View", ["Evaluation", "Live prediction", "Inspect errors", "Search evidence"], horizontal=True)

if mode == "Evaluation":
    a, b, c = st.columns(3)
    a.metric("Held-out customers", f"{len(cases):,}")
    b.metric("Actual churners", f"{cases.actual.sum():,}")
    c.metric("Model disagreements", f"{cases.outcome.str.startswith('Only').sum():,}")
    st.dataframe(metrics[["Model", *QUALITY, "Brier"]].round(4), hide_index=True)
    st.caption("Decision threshold 0.5. Average precision summarizes the precision–recall curve. Lower Brier score indicates smaller probability errors.")
    st.plotly_chart(px.bar(metrics.melt(id_vars="Model", value_vars=QUALITY), x="variable", y="value",
                           color="Model", barmode="group", labels={"variable":"Metric","value":"Score"}))
    left, right = st.columns(2)
    for col, row in zip([left, right], metrics.to_dict("records")):
        mat = [[row["TN"], row["FP"]], [row["FN"], row["TP"]]]
        col.plotly_chart(px.imshow(mat, text_auto=True, title=row["Model"], x=["Stay","Churn"], y=["Stay","Churn"],
                                   labels={"x":"Predicted","y":"Actual","color":"Rows"}, color_continuous_scale="Blues"))
    curves = []
    for name, column in [(ML,"ml_p"), (DL,"dl_p")]:
        fpr, tpr, _ = roc_curve(cases.actual, cases[column])
        precision, recall, _ = precision_recall_curve(cases.actual, cases[column], drop_intermediate=True)
        curves.extend([pd.DataFrame({"x":fpr, "y":tpr, "Model":name, "curve":"ROC"}),
                       pd.DataFrame({"x":recall, "y":precision, "Model":name, "curve":"PR"})])
    curves = pd.concat(curves)
    for col, kind, x, y in [(left,"ROC","False-positive rate","True-positive rate"),(right,"PR","Recall","Precision")]:
        col.plotly_chart(px.line(curves[curves.curve == kind], x="x", y="y", color="Model",
                                 title=kind + " curve", labels={"x":x, "y":y}))
    st.subheader("How large is the difference?")
    st.caption("95% paired bootstrap intervals for DL minus ML, from 2,000 stratified resamples of the holdout. These describe sampling variation for this fitted pair.")
    st.dataframe(intervals.round(4), hide_index=True)
    st.subheader("Resource use")
    st.dataframe(metrics[["Model","pipeline_bytes","training_seconds"]], hide_index=True)
    st.caption("Stored pipeline sizes include preprocessing. ML time is archived estimator fit time. DL time includes validation between epochs. Timing runs used different environments. Use Live prediction for same-machine inference.")
    if (RUN / "latency.csv").exists():
        st.dataframe(pd.read_csv(RUN / "latency.csv").round(3), hide_index=True)
        st.caption("Median and 95th percentile milliseconds over 100 warmed, single-customer requests per model on the same machine, including preprocessing.")
    st.subheader("When outreach capacity is limited")
    budget = st.slider("Highest-risk customers to review (% of holdout)", 1, 50, 10)
    k = max(1, len(cases) * budget // 100)
    summary = []
    for name, column in [(ML,"ml_p"), (DL,"dl_p")]:
        ranked = cases.sort_values([column,"row"], ascending=[False,True]).head(k)
        hits = int(ranked.actual.sum())
        summary.append({"Model":name, "Customers reviewed":k, "Actual churners found":hits,
                        "Precision at budget":hits/k, "Recall at budget":hits/cases.actual.sum()})
    st.dataframe(pd.DataFrame(summary), hide_index=True)
    st.caption("Ranks both models at the same review budget. Sample row breaks score ties. These figures measure churner identification; retention effectiveness requires intervention outcomes.")
    st.download_button("Download measured results", metrics.to_csv(index=False), "ml_dl_metrics.csv")

elif mode == "Live prediction":
    mode_input = st.radio("Customer input", ["Held-out customer", "Enter customer details"], horizontal=True)
    if mode_input == "Held-out customer":
        j = st.number_input("Position in holdout", 0, len(cases)-1, 0)
        case = cases.iloc[j]
        raw = sample().iloc[[int(case["row"])]][RAW_COLUMNS]
        st.caption(f"Sample row {int(case['row'])} · Actual outcome: {'Churn' if case.actual else 'No churn'}")
        st.dataframe(raw, hide_index=True)
    else:
        st.caption("An empty field means the value is missing. Both models receive the same raw inputs.")
        vals = {}
        cols = st.columns(3)
        labels = {"montant":"Top-up amount", "data_volume":"Data volume", "frequence_rech":"Refill count",
                  "arpu_segment":"Average revenue segment", "frequence":"Income-generating events",
                  "regularity":"Activity days (1–62)", "orange":"Calls to Orange", "tigo":"Calls to Tigo",
                  "on_net":"On-network calls", "revenue":"Revenue"}
        tenure = cols[0].selectbox("Tenure", ["Unknown", *TENURE_ORDER])
        vals["tenure"] = np.nan if tenure == "Unknown" else TENURE_ORDER.index(tenure)
        for i, (key, label) in enumerate(labels.items()):
            vals[key] = cols[(i+1)%3].number_input(label, min_value=1 if key=="regularity" else 0,
                max_value=62 if key=="regularity" else None, value=None, step=1)
        raw = pd.DataFrame([vals], columns=RAW_COLUMNS).astype("float32")
    if st.button("Compare predictions", type="primary"):
        ensemble = load_pipeline("optimized")
        network = load_network(DL_FILE.stat().st_mtime_ns)
        pair = predict_pair(raw, ensemble, network)
        same = pair.prediction.nunique() == 1
        st.subheader("Models agree" if same else "Models disagree")
        st.dataframe(pair, hide_index=True)
        st.caption("Churn probability always refers to class 1. Time in milliseconds includes preprocessing and scoring for this request. Model loading is excluded.")
        medians = np.expm1(network.named_steps["prepare"].named_steps["impute"].statistics_)
        probes = pd.concat([raw] * len(RAW_COLUMNS), ignore_index=True)
        for i, median in enumerate(medians):
            probes.iat[i, i] = median
        impact = pd.DataFrame({"Input": RAW_COLUMNS,
            "ML change": ensemble.predict(probes)["ensemble"] - pair.churn_probability.iloc[0],
            "DL change": network.predict_proba(probes)[:,1] - pair.churn_probability.iloc[1]})
        st.markdown("**Which inputs move these predictions?**")
        st.caption("Each row replaces one field with its training median and measures the change in churn probability. This measures model sensitivity. A causal retention effect would require intervention data.")
        st.dataframe(impact.round(4), hide_index=True)

elif mode == "Inspect errors":
    counts = cases.outcome.value_counts().rename_axis("Outcome").reset_index(name="Rows")
    st.dataframe(counts, hide_index=True)
    kind = st.selectbox("Inspect outcome", ["Only DL correct","Only ML correct","Both wrong","Both correct"])
    subset = cases[cases.outcome == kind].copy()
    subset["gap"] = (subset.ml_p-subset.dl_p).abs()
    subset = subset.nlargest(100,"gap")
    st.caption("Up to 100 customers with the largest probability gap in the selected group. Row is the position in the cleaned sample.")
    if len(subset):
        fields = sample().iloc[subset.row][RAW_COLUMNS].reset_index(drop=True)
        st.dataframe(pd.concat([subset.reset_index(drop=True), fields], axis=1), hide_index=True)

else:
    st.caption("Search measured results and paper findings. Each retrieved passage identifies its source.")
    question = st.text_input("Question", placeholder="How many churners did each model miss?")
    if st.button("Find evidence") and question.strip():
        docs = retrieve(question, corpus(metrics, cases))
        model = os.environ.get("CHURN_OLLAMA_MODEL")
        if model and docs:
            try:
                docs = select_excerpts(question, docs, model)
            except (OSError, ValueError, KeyError, TypeError):
                st.info("Local model unavailable. Showing retrieved passages.")
        if not docs:
            st.info("No supporting passage found. Try a metric name, false alarms, missed churners, or model agreement.")
        for _, source, passage in docs:
            st.write(passage)
            st.caption(source)
