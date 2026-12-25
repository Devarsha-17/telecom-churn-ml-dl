"""PAGE 8 - Explainable AI: SHAP (global + individual), LIME, fold stability. Uses saved holdout SHAP values."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import RESULTS_DIR
from src.explain import RAW_COLUMNS, load_pipeline

EX = RESULTS_DIR / "explain"; FO = RESULTS_DIR / "feature_optimization"
st.title("🔍 Explainable AI")
if not (EX / "shap_holdout_optimized.parquet").exists():
    st.error("Run `python scripts/09_explain.py` first."); st.stop()
which = st.radio("Model", ["optimized", "baseline"], horizontal=True,
                 format_func=lambda w: "Optimized subset (3 features)" if w == "optimized" else "Paper nine features")
sh = pd.read_parquet(EX / f"shap_holdout_{which}.parquet")
feats = [c[:-6] for c in sh.columns if c.endswith("__shap")]
st.caption(f"SHAP values for {len(sh):,} randomly chosen HOLDOUT customers (sample-trained model). Ensemble SHAP = 2:1:3 weighted average of "
           "XGBoost, CatBoost and LightGBM TreeSHAP values in log-odds, an approximation of the probability-space vote.")
t1, t2, t3, t4 = st.tabs(["SHAP summary & importance", "Individual explanation (SHAP + LIME)", "Importance stability across folds", "Reading the results"])

with t1:
    imp = pd.read_csv(EX / f"shap_importance_{which}.csv").sort_values("mean_abs_shap")
    a, b = st.columns(2)
    a.plotly_chart(px.bar(imp, x="mean_abs_shap", y="feature", orientation="h", title="SHAP feature importance (mean |SHAP|)"), width="stretch")
    rng = np.random.RandomState(0); rows = []
    for f in imp.feature:
        v = sh[f"{f}__value"]; pct = v.rank(pct=True)
        rows.append(pd.DataFrame({"feature": f, "shap": sh[f"{f}__shap"], "value": v, "value_percentile": pct,
                                  "y": list(imp.feature).index(f) + rng.uniform(-0.3, 0.3, len(sh))}))
    bee = pd.concat(rows).sample(min(9000, len(rows) * len(sh)), random_state=0)
    fig = go.Figure(go.Scattergl(x=bee.shap, y=bee.y, mode="markers", marker=dict(size=4, color=bee.value_percentile, colorscale="RdBu_r",
                    showscale=True, colorbar=dict(title="feature value<br>(percentile)")), text=bee.feature + ": " + bee.value.round(1).astype(str)))
    fig.update_layout(title="SHAP summary (beeswarm)", yaxis=dict(tickmode="array", tickvals=list(range(len(imp))), ticktext=list(imp.feature)),
                      xaxis_title="SHAP value (impact on log-odds of churn)", height=420)
    b.plotly_chart(fig, width="stretch")
    st.download_button("Download SHAP importance (CSV)", imp.to_csv(index=False).encode(), f"shap_importance_{which}.csv")

with t2:
    ex = json.loads((EX / "examples.json").read_text())
    names = {"true_positive": "Correctly predicted churner", "true_negative": "Correctly predicted non-churner",
             "false_positive": "False alarm (predicted churn, actually stayed)", "false_negative": "Missed churner"}
    choice = st.selectbox("Example customer (from the holdout set)", list(names), format_func=names.get)
    e = ex[choice]; pipe = load_pipeline(which)
    raw = pipe.make_raw(e["row"]); Z = pipe.scaled(raw); U = pipe.units(raw)
    sv, base = pipe.shap_values(Z.to_numpy()); proba = pipe.proba_from_scaled(Z.to_numpy())["ensemble"][0]
    c = st.columns(3); c[0].metric("Predicted churn probability", f"{proba:.3f}"); c[1].metric("Actual", "Churn" if e["actual"] else "No churn")
    c[2].metric("Predicted", "Churn" if proba >= .5 else "No churn")
    order = np.argsort(np.abs(sv[0]))
    fig = go.Figure(go.Waterfall(orientation="h", y=["base value"] + [f"{pipe.features[i]} = {U.iloc[0, i]:.0f}" for i in order] + ["model output"],
                                 x=[base] + list(sv[0][order]) + [0], measure=["absolute"] + ["relative"] * len(order) + ["total"],
                                 connector={"line": {"color": "#999"}}))
    fig.update_layout(title="SHAP waterfall (log-odds of churn)", height=120 + 40 * (len(order) + 2))
    st.plotly_chart(fig, width="stretch")
    st.markdown("**LIME** (local linear approximation; 2000 perturbations):")
    if st.button("Compute LIME explanation"):
        with st.spinner("Running LIME..."):
            lt, lp = pipe.lime(U.to_numpy()[0])
        fig = px.bar(lt.iloc[::-1], x="weight", y="condition", orientation="h", color=lt.iloc[::-1].weight.gt(0).map({True: "towards churn", False: "towards no churn"}),
                     color_discrete_map={"towards churn": "#f97316", "towards no churn": "#3b82f6"}, title=f"LIME (model churn probability {lp:.3f})")
        st.plotly_chart(fig, width="stretch")
        st.caption("LIME and SHAP use different local approximations, so magnitudes differ; the direction and ranking should broadly agree.")

with t3:
    if (FO / "importance_by_fold.csv").exists():
        imp_f = pd.read_csv(FO / "importance_by_fold.csv")
        s = imp_f.groupby("feature").agg(shap_mean=("shap_mean_abs", "mean"), shap_sd=("shap_mean_abs", "std"), shap_rank_mean=("shap_rank", "mean"),
                                         shap_rank_sd=("shap_rank", "std"), perm_rank_mean=("perm_rank", "mean"), perm_rank_sd=("perm_rank", "std")).reset_index()
        s["shap_cv_pct"] = (s.shap_sd / s.shap_mean * 100).round(1)
        pv = imp_f.pivot(index="feature", columns="fold", values="shap_rank").loc[s.sort_values("shap_rank_mean").feature]
        st.plotly_chart(px.imshow(pv, text_auto=True, color_continuous_scale="Blues_r", aspect="auto", labels=dict(x="fold", color="rank"),
                                  title="SHAP rank of each of the paper's nine features in each CV training fold"), width="stretch")
        st.dataframe(s.round(3), hide_index=True, width="stretch")
        st.caption("Rankings are recomputed inside each of the five training folds. `regularity` is rank 1 everywhere; mid-ranked features "
                   "move by a few places between folds, which is why a margin-based selection rule is used instead of a fixed top-k.")

with t4:
    st.markdown("- **`regularity` dominates:** its mean |SHAP| is several times larger than any other feature. High regularity (more activity in "
                "the last 3 months) pushes towards *no churn*; very low regularity pushes strongly towards churn.\n"
                "- The paper reports `regularity` and `montant` as the top drivers; here `regularity` is first and `montant`/`data_volume` follow.\n"
                "- **Caveat:** missing usage is itself linked to churn (Dataset Analysis), and imputed values partly encode that. Explanations describe "
                "the model, not causal drivers of churn.")
