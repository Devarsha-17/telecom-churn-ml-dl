"""PAGE 3 (partial) - Paper reproduction: preprocessing check and Boruta-RF. Reads results/reproduction/*."""
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PAPER_REFERENCE as REF, PAPER_SELECTED_9, RESULTS_DIR

R = RESULTS_DIR / "reproduction"
st.title("🔁 Original Paper Reproduction")
st.caption("Stage 2: preprocessing, Boruta-RF and the 60:40 model reproduction (SHAP/LIME pending). Paper values are references only.")
if not (R / "boruta_meta_sample.json").exists():
    st.error("Run `python scripts/02_imputation_check.py` and `python scripts/03_boruta.py` first."); st.stop()

meta = json.loads((R / "boruta_meta_sample.json").read_text())
st.warning(f"**Sampled result:** {meta['data_file']} (stratified 200k-row development sample); Boruta was fitted on its "
           f"{meta['n_train']:,}-row training partition. The {meta['n_test_untouched']:,}-row test partition was not touched. "
           "A full-data run is needed before final conclusions.")

t1, t2, t3, t4, t5 = st.tabs(["Preprocessing", "Boruta-RF", "Boruta sensitivity", "Model results (60:40)", "Why not 96%?"])

with t1:
    st.markdown("**Pipeline (fitted on training data only):** Bayesian-Ridge iterative imputation "
                "(median start, ≤20 iterations, tol 1e-5) → rounding → `off_net = tigo + orange` → "
                "Robust → Standard → MinMax scaling.")
    d = pd.read_csv(R / "imputation_vs_table3.csv")
    sm = (d.groupby("rule").mean_rel_diff_pct.apply(lambda s: s.abs().mean()).round(2)
          .rename("mean |relative difference| of feature means vs paper Table 3 (%)").reset_index())
    st.subheader("Which `off_net` rule reproduces the paper's post-imputation statistics?")
    st.dataframe(sm, hide_index=True, width="stretch")
    st.caption("Diagnostic only: fitted and applied on the same 200k sample, mimicking the paper's whole-dataset "
               "imputation. Not used for modelling.")
    rule = st.selectbox("Rule", d["rule"].unique(), index=0)
    x = d[d.rule == rule]
    st.dataframe(x[["feature", "our_mean", "paper_mean", "mean_rel_diff_pct", "our_std", "paper_std",
                    "our_max", "paper_max"]], hide_index=True, width="stretch")
    st.info("Means agree closely for most features. `data_volume` and the maxima differ because the 200k sample "
            "does not contain the extreme tail of the full 2.15M rows; this will be re-checked on full data.")

with t2:
    c = st.columns(4)
    c[0].metric("Confirmed", len(meta["selected"])); c[1].metric("Tentative", len(meta["tentative"]))
    c[2].metric("Rejected", len(meta["rejected"])); c[3].metric("Boruta runtime", f"{meta['boruta_seconds']:.0f}s")
    st.subheader("Settings (paper Table 1)")
    st.json({**meta["boruta_settings"], "base_model": "RandomForest", "rf_max_depth": meta["rf_max_depth"],
             "rf_max_depth_note": meta["rf_max_depth_note"]}, expanded=False)
    b = pd.read_csv(R / "boruta_results_sample.csv")
    b["in paper's nine"] = b["in_paper_nine"].map({True: "yes", False: "no"})
    st.dataframe(b[["feature", "decision", "ranking", "in paper's nine"]], hide_index=True, width="stretch")
    if meta["same_as_paper"]:
        st.success("Selected set is identical to the paper's nine features.")
    else:
        st.error(f"Not reproduced. Extra vs paper: {meta['extra_vs_paper'] or 'none'} · "
                 f"missing vs paper: {meta['missing_vs_paper'] or 'none'}. All nine paper features were confirmed, "
                 "but Boruta also confirmed `tenure`, which the paper reports as eliminated.")
    st.markdown("**What this means for the project:** the paper's nine features remain the optimization baseline "
                "(as planned), and the 10-feature Boruta set is reported as a separate candidate. "
                "Note the paper ran Boruta before splitting; here it uses the training partition only.")
    st.download_button("Download Boruta results (CSV)", b.to_csv(index=False).encode(), "boruta_results.csv")

with t3:
    sp = R / "boruta_sensitivity_sample.csv"
    if sp.exists():
        s = pd.read_csv(sp)
        st.dataframe(s, hide_index=True, width="stretch")
        st.caption("Same training sample, different RF depth / seed / `perc` (100 = Boruta's stricter threshold).")
    else:
        st.info("Run `python scripts/04_boruta_sensitivity.py`.")

M = R / "models"
with t4:
    modes = [m for m in ("paper_params", "tuned") if (M / f"metrics_sample_{m}.csv").exists()]
    if not modes:
        st.info("Run `python scripts/05_reproduce_models.py`.")
    else:
        mode = st.radio("Hyper-parameters", modes, horizontal=True,
                        format_func=lambda m: "Paper Table 7 values" if m == "paper_params" else "Our RandomizedSearchCV (6 iterations, 3-fold, F1)")
        mm = json.loads((M / f"meta_sample_{mode}.json").read_text())
        st.warning(f"**Sampled result** ({mm['data_file']}): trained on {mm['n_train']:,} rows "
                   f"({mm['smote']['n_after_smote']:,} after SMOTE), evaluated once on {mm['n_test']:,} untouched test rows. "
                   "Features: the paper's nine. Leakage-safe pipeline.")
        res = pd.read_csv(M / f"metrics_sample_{mode}.csv")
        ref = REF["metrics_test_60_40"]
        mets = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
        ens = res[res.model == "ensemble"].iloc[0]
        c = st.columns(6)
        for col, k in zip(c, mets):
            col.metric(k.replace("_", "-").upper(), f"{ens[k]:.4f}", f"{ens[k] - ref[k]:+.4f} vs paper", delta_color="off")
        st.caption("Ensemble (XGBoost 2 : CatBoost 1 : LightGBM 3). Deltas compare with the paper's reference values; "
                   "see the 'Why not 96%?' tab.")
        st.dataframe(res[["model"] + mets + ["train_seconds", "predict_seconds"]].round(4), hide_index=True, width="stretch")
        a, b = st.columns(2)
        long = res.melt(id_vars="model", value_vars=["accuracy", "precision", "recall", "f1"], var_name="metric")
        a.plotly_chart(px.bar(long, x="metric", y="value", color="model", barmode="group", title="Metrics by model"), width="stretch")
        cm = [[ens.tn, ens.fp], [ens.fn, ens.tp]]
        b.plotly_chart(px.imshow(cm, text_auto=",", x=["No churn", "Churn"], y=["No churn", "Churn"], color_continuous_scale="Blues",
                                 labels=dict(x="Predicted", y="Actual"), title="Ensemble confusion matrix (test)"), width="stretch")
        cv = pd.read_csv(M / f"curves_sample_{mode}.csv")
        a, b = st.columns(2)
        a.plotly_chart(px.line(cv[cv.curve == "roc"], x="x", y="y", color="model", title="ROC curves",
                               labels=dict(x="False positive rate", y="True positive rate")), width="stretch")
        b.plotly_chart(px.line(cv[cv.curve == "pr"], x="x", y="y", color="model", title="Precision-recall curves",
                               labels=dict(x="Recall", y="Precision")), width="stretch")
        st.download_button("Download metrics (CSV)", res.to_csv(index=False).encode(), f"reproduction_metrics_{mode}.csv")

with t5:
    dg = M / "leakage_diagnostic_sample.csv"
    st.markdown("Our leakage-safe accuracy/F1 (~0.85 / ~0.64) is far below the paper's reported 0.9644 / 0.9025. "
                "Hyper-parameter tuning does not close the gap. The paper's Fig. 2 shows `churn` inside the table that "
                "is imputed, and missing usage is strongly tied to churn (see Dataset Analysis). "
                "The diagnostic below re-runs the same models under three shortcuts.")
    if dg.exists():
        d = pd.read_csv(dg)
        st.dataframe(d[["scenario", "description", "accuracy", "precision", "recall", "f1", "roc_auc"]].round(4),
                     hide_index=True, width="stretch")
        st.plotly_chart(px.bar(d.melt(id_vars="scenario", value_vars=["accuracy", "f1", "roc_auc"]), x="scenario", y="value",
                               color="variable", barmode="group", title="Diagnostic scenarios (200k sample)"), width="stretch")
        st.error("**Diagnostic only, not a result.** Scenario A (churn column present when imputing) reaches metrics very close "
                 "to the paper's. This is consistent with, but does not prove, that the paper's numbers include target leakage; "
                 "we cannot see the authors' code. Such a model could not be used in practice because churn is unknown at "
                 "prediction time. This project therefore reports the leakage-safe results as its own.")
    else:
        st.info("Run `python scripts/06_leakage_diagnostic.py`.")
