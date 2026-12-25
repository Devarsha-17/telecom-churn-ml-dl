"""PAGE 9 - Customer churn prediction with the SAVED final model and its matching preprocessing pipeline."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import RESULTS_DIR, TENURE_ORDER
from src.explain import load_pipeline

EX = RESULTS_DIR / "explain"
st.title("📞 Customer Churn Prediction")
if not (EX / "examples.json").exists():
    st.error("Run `python scripts/09_explain.py` first."); st.stop()
st.caption("Uses the saved preprocessing pipeline and ensemble (trained on the 200k development sample). Leave a field as 'not available' "
           "and the saved Bayesian-Ridge imputer fills it, exactly as during training.")
which = st.radio("Model", ["optimized", "baseline"], horizontal=True,
                 format_func=lambda w: "Optimized (montant, data_volume, regularity)" if w == "optimized" else "Paper nine features")
pipe = load_pipeline(which)
ex = json.loads((EX / "examples.json").read_text())
FIELDS = {"montant": "Top-up amount (montant)", "frequence_rech": "Number of refills (frequence_rech)", "revenue": "Monthly revenue (revenue)",
          "arpu_segment": "Avg. income, 3 months (arpu_segment)", "frequence": "Times income generated (frequence)",
          "data_volume": "Data connections (data_volume)", "on_net": "On-network calls (on_net)", "orange": "Calls to Orange (orange)",
          "tigo": "Calls to Tigo (tigo)", "regularity": "Activity days, last 3 months (regularity, 1-62)"}
@st.cache_data
def observed_medians():
    from src.config import PROCESSED_DIR
    f = next(PROCESSED_DIR.glob("cleaned_sample_*.parquet"), None)
    return pd.read_parquet(f, columns=list(FIELDS)).median() if f else pd.Series(0.0, index=list(FIELDS))


med = observed_medians()
defaults = {k: float(med[k]) for k in FIELDS}; defaults["tenure"] = TENURE_ORDER[-1]


def load_example():
    k = st.session_state.get("example")
    if k and k != "(none)":
        row = ex[k]["row"]
        st.session_state["tenure"] = TENURE_ORDER[int(row["tenure"])] if row["tenure"] is not None else TENURE_ORDER[-1]
        for f in FIELDS:
            st.session_state[f"na_{f}"] = row[f] is None
            st.session_state[f] = float(row[f]) if row[f] is not None else defaults[f]


st.selectbox("Load an example from the holdout set", ["(none)"] + list(ex), key="example", on_change=load_example,
             format_func=lambda k: k.replace("_", " ") if k == "(none)" else f"{k.replace('_', ' ')} (actual: {'churn' if ex[k]['actual'] else 'no churn'})")
for _k, _v in {"tenure": defaults["tenure"], **{f: defaults[f] for f in FIELDS}, **{f"na_{f}": False for f in FIELDS}}.items():
    st.session_state.setdefault(_k, _v)   # initialise once; widgets below read their values from session state
used = set(pipe.features)
vals = {}
c0, *cols = st.columns(4)
vals["tenure"] = c0.selectbox("Tenure", TENURE_ORDER, key="tenure")
for i, (f, label) in enumerate(FIELDS.items()):
    col = cols[i % 3] if i < 9 else cols[0]
    with col:
        na = st.checkbox("not available", key=f"na_{f}")
        v = st.number_input(label + (" ★" if f in used else ""), min_value=0.0, key=f, disabled=na)
        vals[f] = np.nan if na else v
st.caption("★ = used directly by the selected model. Other fields only help the imputer when a ★ field is not available.")

if st.button("Predict churn", type="primary"):
    raw = pipe.make_raw(vals); Z = pipe.scaled(raw); U = pipe.units(raw)
    probs = pipe.proba_from_scaled(Z.to_numpy()); p = float(probs["ensemble"][0])
    a, b = st.columns([1, 1])
    a.metric("Prediction", "CHURN" if p >= 0.5 else "NO CHURN"); a.metric("Churn probability", f"{p:.1%}")
    b.plotly_chart(go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number={"suffix": "%"},
                   gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#f97316" if p >= .5 else "#3b82f6"},
                          "threshold": {"line": {"color": "black", "width": 3}, "value": 50}})).update_layout(height=230, margin=dict(t=20, b=0)), width="stretch")
    st.caption("Decision threshold 0.5 (as in the paper). Per-model probabilities: " + ", ".join(f"{k} {v[0]:.3f}" for k, v in probs.items() if k != "ensemble"))
    sv, base = pipe.shap_values(Z.to_numpy())
    d = pd.DataFrame({"feature": [f"{f} = {U.iloc[0][f]:.0f}" for f in pipe.features], "contribution": sv[0]}).sort_values("contribution")
    d["direction"] = np.where(d.contribution > 0, "towards churn", "towards no churn")
    st.plotly_chart(px.bar(d, x="contribution", y="feature", orientation="h", color="direction", title="Important factors for this prediction (SHAP, log-odds)",
                           color_discrete_map={"towards churn": "#f97316", "towards no churn": "#3b82f6"}), width="stretch")
    if raw.iloc[0][["montant", "frequence_rech", "revenue", "arpu_segment", "frequence", "data_volume", "on_net", "orange", "tigo"]].isna().all():
        st.warning("All usage fields are missing. In the data such customers churn about half the time, so the model leans on that pattern.")
    st.info("Research prototype trained on a 200k sample with a leakage-safe pipeline (about 0.85 accuracy / 0.64 F1 on held-out data). "
            "It is not a production churn scorer.")
