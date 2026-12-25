"""PAGE 1 - Project overview."""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import RESULTS_DIR

FO = RESULTS_DIR / "feature_optimization"
st.title("📡 Feature Optimization for Telecom Customer Churn Prediction")
st.page_link("pages/paired_comparison.py", label="Compare the ML ensemble and deep neural network", icon="⚖️")
st.subheader("Reproduction, feature selection and validation of an explainable machine-learning pipeline")
a, b = st.columns(2)
a.markdown("### Research problem\nChurn prediction on the Expresso dataset (2.15M customers, 19% churn). The base paper (Asif, Arif & Mukheimer, "
           "2025) reports about 96% accuracy with a nine-feature XGBoost + CatBoost + LightGBM ensemble. It is unclear whether all nine features are "
           "needed, and whether the reported figures hold under a leakage-safe protocol.")
b.markdown("### Research objective\n1. Reproduce the paper's pipeline.\n2. Test whether its nine selected features can be reduced without losing "
           "predictive performance, using permutation importance, SHAP and removal experiments judged by stratified 5-fold CV.\n"
           "3. Re-run the same methodology with the optimized subset and compare accuracy and cost.")
a, b = st.columns(2)
a.markdown("### Base-paper methodology\nCleaning (drop 7 columns, `off_net = tigo + orange`) → ordinal encoding → Bayesian-Ridge iterative imputation → "
           "Robust → Standard → MinMax scaling → Boruta-RF → 60:40 split → SMOTE (training only) → XGBoost 2 / CatBoost 1 / LightGBM 3 soft vote "
           "(RandomizedSearchCV) → SHAP and LIME.")
b.markdown("### Our contribution\nFeature optimization with a pre-specified, margin-based selection rule; every fitted step (imputation, scaling, rankings, SMOTE) "
           "is fitted on training folds only; the holdout is used once. We also test the paper's reported performance for leakage.")
st.markdown("### Workflow")
st.graphviz_chart("""
digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#e0ecff", fontname="Helvetica"];
 raw [label="Train.csv\\n2,154,048 rows"]; clean [label="Stateless cleaning\\n(11 features)"]; split [label="80% development\\n20% holdout"];
 subgraph cluster_cv { label="Stratified 5-fold CV (per fold, training part only)"; style=dashed;
   prep [label="Impute + off_net\\n+ sequential scaling"]; rank [label="Permutation + SHAP\\nrankings"]; sub [label="Candidate subsets\\n(top-k, remove 1/2)"];
   smote [label="SMOTE"]; mod [label="LightGBM screening\\n→ full ensemble"]; val [label="Validation fold\\nmetrics"]; prep->rank->sub->smote->mod->val; }
 rule [label="Selection rule\\n(non-inferiority margin)", fillcolor="#ffe9c7"]; final [label="Final model"]; hold [label="Holdout\\n(used once)", fillcolor="#d6f5d6"]; xai [label="SHAP / LIME\\nCustomer prediction"];
 raw->clean->split->prep; val->rule->final->hold; final->xai; }
""")
st.markdown("### Status of results (sample-based)")
if (FO / "holdout_metrics.csv").exists():
    ho = pd.read_csv(FO / "holdout_metrics.csv").set_index("config"); sel = json.loads((FO / "selected_features.json").read_text())
    c = st.columns(4)
    c[0].metric("Features: paper → optimized", f"9 → {len(sel['optimized_features'])}")
    c[1].metric("Holdout F1 (paper nine / optimized)", f"{ho.loc['baseline_9', 'f1']:.3f} / {ho.loc['optimized', 'f1']:.3f}")
    c[2].metric("Holdout PR-AUC", f"{ho.loc['baseline_9', 'pr_auc']:.3f} / {ho.loc['optimized', 'pr_auc']:.3f}")
    c[3].metric("Paper's reported accuracy", "0.9644", f"ours ≈ {ho.loc['baseline_9', 'accuracy']:.3f}", delta_color="off")
st.warning("All experiments here ran on a 200k-row stratified sample of the dataset (the development machine has 1 CPU / 3 GB). Full-data runs are pending. "
           "The paper's metrics are reference values only; our leakage-safe results are lower, and a diagnostic (Paper Reproduction → 'Why not 96%?') "
           "shows that imputing with the churn column present reproduces the paper's figures.")
