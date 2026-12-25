"""PAGE 4 - Feature optimization (main contribution). Reads results/feature_optimization/* and results/reproduction/*."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PAPER_SELECTED_9, RESULTS_DIR

FO, RP = RESULTS_DIR / "feature_optimization", RESULTS_DIR / "reproduction"
st.title("🧪 Feature Optimization")
need = ["screening_summary.csv", "importance_by_fold.csv", "selected_features.json"]
if not all((FO / n).exists() for n in need):
    st.error("Run `scripts/07_feature_screening.py` then `scripts/08_select_and_validate.py` first."); st.stop()

scr = pd.read_csv(FO / "screening_summary.csv")
imp = pd.read_csv(FO / "importance_by_fold.csv")
sel = json.loads((FO / "selected_features.json").read_text())
sens = pd.read_csv(FO / "selection_sensitivity.csv")
has_final = (FO / "holdout_metrics.csv").exists()

st.warning("**Sampled result.** 200k-row stratified development sample: 80% development set (5-fold CV, all selection decisions) and "
           "20% holdout used once at the end. Screening model: LightGBM (paper parameters, SMOTE inside each training fold); "
           "finalists are re-validated with the full 2:1:3 ensemble. Importance rankings are recomputed inside every training fold.")

tabs = st.tabs(["Feature pool", "Importance (Permutation & SHAP)", "Removal experiments", "Subset comparison",
                "Optimized subset", "Original vs optimized"])

# ------------------------------------------------------------------------------------------------ pool
with tabs[0]:
    boru = pd.read_csv(RP / "boruta_results_sample.csv") if (RP / "boruta_results_sample.csv").exists() else None
    c = st.columns(4)
    c[0].metric("Raw predictors", 17); c[1].metric("After cleaning", 11); c[2].metric("After off_net", 10)
    c[3].metric("Paper's Boruta set", len(PAPER_SELECTED_9))
    st.markdown(f"**Paper's nine selected features (optimization baseline):** `{'`, `'.join(PAPER_SELECTED_9)}`")
    if boru is not None:
        st.markdown("**Our Boruta-RF run (leakage-safe, sample):** "
                    f"{(boru.decision == 'confirmed').sum()} confirmed, {(boru.decision == 'rejected').sum()} rejected. "
                    "All nine paper features were confirmed and so was `tenure` (not in the paper's list); it is carried as the "
                    "`boruta_10` candidate.")
        st.dataframe(boru[["feature", "decision", "ranking", "in_paper_nine"]], hide_index=True, width="stretch")

# ------------------------------------------------------------------------------------------ importance
with tabs[1]:
    g = imp.groupby("feature").agg(perm=("perm_importance", "mean"), perm_sd=("perm_importance", "std"),
                                   shap=("shap_mean_abs", "mean"), shap_sd=("shap_mean_abs", "std"),
                                   perm_rank=("perm_rank", "mean"), shap_rank=("shap_rank", "mean")).reset_index()
    a, b = st.columns(2)
    d = g.sort_values("perm")
    a.plotly_chart(px.bar(d, x="perm", y="feature", error_x="perm_sd", orientation="h",
                          title="Permutation importance (drop in validation PR-AUC)",
                          labels={"perm": "mean ± sd over 5 training folds"}), width="stretch")
    d = g.sort_values("shap")
    b.plotly_chart(px.bar(d, x="shap", y="feature", error_x="shap_sd", orientation="h",
                          title="SHAP importance (mean |SHAP|, log-odds)",
                          labels={"shap": "mean ± sd over 5 training folds"}), width="stretch")
    st.caption("Both are computed on a held-out inner split of each TRAINING fold, so the outer validation folds never influence rankings.")
    st.subheader("Rank stability across folds")
    a, b = st.columns(2)
    for col, m, t in ((a, "perm_rank", "Permutation rank"), (b, "shap_rank", "SHAP rank")):
        pv = imp.pivot(index="feature", columns="fold", values=m).loc[g.sort_values(m.replace("_rank", "") if False else "perm_rank").feature]
        col.plotly_chart(px.imshow(pv, text_auto=True, color_continuous_scale="Blues_r", aspect="auto", title=t,
                                   labels=dict(x="fold", color="rank")), width="stretch")
    st.dataframe(g.round(4), hide_index=True, width="stretch")
    st.info("`regularity` is ranked first by both methods in every fold and carries most of the signal; the remaining eight features "
            "contribute little each. Permutation and SHAP disagree on the middle ranks (e.g. `off_net`, `data_volume`): permutation "
            "importance is diluted by correlated features, SHAP is not.")
    st.download_button("Download importances (CSV)", imp.to_csv(index=False).encode(), "importance_by_fold.csv")

# ------------------------------------------------------------------------------------------ removal
with tabs[2]:
    l1 = scr[scr.candidate.str.startswith("drop1_")].copy(); l1["removed"] = l1.candidate.str.replace("drop1_", "")
    base_pr = scr.loc[scr.candidate == "baseline_9", "pr_auc_mean"].iloc[0]
    st.subheader("Remove one feature at a time")
    fig = px.bar(l1.sort_values("d_pr_auc_mean"), x="d_pr_auc_mean", y="removed", error_x="d_pr_auc_se", orientation="h",
                 labels={"d_pr_auc_mean": "change in CV PR-AUC vs 9-feature baseline (mean ± s.e., 5 folds)", "removed": "feature removed"})
    fig.add_vline(x=0, line_dash="dot")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(l1[["removed", "n_features", "pr_auc_mean", "pr_auc_std", "f1_mean", "roc_auc_mean", "d_pr_auc_mean", "d_pr_auc_se",
                     "wins_vs_baseline_pr_auc", "acceptable"]].sort_values("d_pr_auc_mean", ascending=False).round(4),
                 hide_index=True, width="stretch")
    st.subheader("Remove two features (all 36 pairs)")
    l2 = scr[scr.candidate.str.startswith("drop2_")].copy()
    pr = l2.candidate.str.replace("drop2_", "").str.split("+", expand=True)
    mat = pd.DataFrame(np.nan, index=PAPER_SELECTED_9, columns=PAPER_SELECTED_9)
    for (x, y_), v in zip(pr.values, l2.d_pr_auc_mean):
        mat.loc[x, y_] = v; mat.loc[y_, x] = v
    st.plotly_chart(px.imshow(mat, color_continuous_scale="RdBu", color_continuous_midpoint=0, text_auto=".4f", aspect="auto",
                              title="Change in CV PR-AUC when BOTH features are removed"), width="stretch")
    st.caption("Every pair that includes `regularity` is clearly worse; the other 28 pairs range from −0.003 to +0.0005 PR-AUC versus the baseline (the weakest of them also lose a little).")

# ------------------------------------------------------------------------------------------ comparison
with tabs[3]:
    fam_names = {"baseline": "Baseline (paper 9)", "boruta": "Boruta (10)", "perm": "Permutation top-k",
                 "shap": "SHAP top-k", "drop1": "Remove 1", "drop2": "Remove 2"}
    scr["method"] = scr.family.map(fam_names)
    fig = px.scatter(scr, x="n_features", y="pr_auc_mean", error_y="pr_auc_std", color="method", symbol="acceptable",
                     hover_name="candidate", labels={"pr_auc_mean": "CV PR-AUC (mean ± sd)", "n_features": "number of features"},
                     title="Feature count versus validation performance (5-fold CV)")
    fig.add_hline(y=scr.loc[scr.candidate == "baseline_9", "pr_auc_mean"].iloc[0], line_dash="dot", annotation_text="baseline")
    st.plotly_chart(fig, width="stretch")
    pick = st.multiselect("Show methods", list(fam_names.values()), default=list(fam_names.values()))
    show = scr[scr.method.isin(pick)][["candidate", "method", "n_features", "accuracy_mean", "precision_mean", "recall_mean", "f1_mean",
                                       "roc_auc_mean", "pr_auc_mean", "pr_auc_std", "d_pr_auc_mean", "train_seconds_mean",
                                       "predict_seconds_mean", "acceptable"]]
    st.dataframe(show.round(4), hide_index=True, width="stretch")
    st.download_button("Download subset comparison (CSV)", scr.to_csv(index=False).encode(), "feature_subset_comparison.csv")

# ------------------------------------------------------------------------------------------ optimized
with tabs[4]:
    r = sel["rule"]
    st.subheader("Selection rule (fixed before looking at results)")
    st.markdown(f"A subset is **acceptable** if, over the same five folds, its mean *paired* difference to the 9-feature baseline is "
                f"≥ −{r['margin_pr_auc']} PR-AUC **and** ≥ −{r['margin_f1']} F1. The acceptable subset with the **fewest features** "
                "wins (ties: higher PR-AUC). Fewer features are never assumed to be better: subsets outside the margin are rejected.")
    c = st.columns(3)
    c[0].metric("Optimized subset", sel["optimized_candidate"])
    c[1].metric("Features kept", len(sel["optimized_features"]), f"{len(sel['optimized_features']) - 9} vs paper's 9", delta_color="off")
    c[2].metric("Features removed", len(sel["removed_vs_paper_nine"]))
    a, b = st.columns(2)
    a.success("**Retained:** " + ", ".join(f"`{f}`" for f in sel["optimized_features"]))
    b.error("**Removed:** " + ", ".join(f"`{f}`" for f in sel["removed_vs_paper_nine"]))
    st.caption("For ranking-based winners the final set is the top-k by mean rank over the five training-fold rankings.")
    st.subheader("How sensitive is the choice to the margin?")
    st.dataframe(sens, hide_index=True, width="stretch")
    st.caption("A zero margin keeps 7 features; margins of 0.001-0.002 give 3; larger margins start to cut into performance. "
               "The margin is a judgement call and is reported openly.")
    cand = scr[scr.n_features <= 9].copy()
    st.subheader("Acceptable subsets")
    st.dataframe(cand[cand.acceptable].sort_values(["n_features", "pr_auc_mean"], ascending=[True, False])[
        ["candidate", "n_features", "pr_auc_mean", "d_pr_auc_mean", "d_pr_auc_se", "f1_mean", "d_f1_mean", "wins_vs_baseline_pr_auc"]].head(15).round(4),
        hide_index=True, width="stretch")

# ------------------------------------------------------------------------------------------ original vs optimized
with tabs[5]:
    if not has_final:
        st.info("Final validation not finished yet: run `scripts/08_select_and_validate.py`."); st.stop()
    cvs = pd.read_csv(FO / "ensemble_cv_summary.csv"); cvf = pd.read_csv(FO / "ensemble_cv_folds.csv")
    st.subheader("Full 2:1:3 ensemble, stratified 5-fold CV (development set)")
    cols = ["config", "n_features", "accuracy_mean", "precision_mean", "recall_mean", "f1_mean", "roc_auc_mean", "pr_auc_mean",
            "pr_auc_std", "f1_std", "train_seconds_mean", "predict_seconds_mean"]
    st.dataframe(cvs[cols].round(4), hide_index=True, width="stretch")
    main = cvf[~cvf.config.str.contains(r"\|")]
    st.plotly_chart(px.box(main, x="config", y="pr_auc", points="all", title="PR-AUC per fold (same five folds for every subset)"), width="stretch")
    st.subheader("Holdout (touched once, final configuration)")
    ho = pd.read_csv(FO / "holdout_metrics.csv")
    st.dataframe(ho.drop(columns=["features"]).round(4), hide_index=True, width="stretch")
    rr = FO / "rerun_60_40_optimized_vs_paper.csv"
    if rr.exists():
        st.subheader("Paper methodology re-run (60:40, Table 7 parameters): paper nine vs optimized")
        st.dataframe(pd.read_csv(rr).round(4), hide_index=True, width="stretch")
    st.download_button("Download ensemble CV results (CSV)", cvf.to_csv(index=False).encode(), "ensemble_cv_folds.csv")
