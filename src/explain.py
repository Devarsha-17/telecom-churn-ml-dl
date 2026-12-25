"""Saved final pipeline (preprocessor + 2:1:3 ensemble) with SHAP and LIME explanations.

Customer input is a RAW row with the 11 cleaned columns (tenure as text or ordinal, montant ... regularity, orange, tigo);
any value may be NaN: the saved preprocessor imputes it exactly as during training.
SHAP for the ensemble = weighted average (2:1:3) of the three models' TreeSHAP values (log-odds); this is an approximation
of the probability-space soft vote and is labelled as such in the app.
"""
from __future__ import annotations

import json
import streamlit as st

import joblib
import numpy as np
import pandas as pd
import shap

from .config import MODELS_DIR, RESULTS_DIR, TENURE_ORDER
from .models import ENSEMBLE_WEIGHTS, weighted_soft_vote

FINAL = MODELS_DIR / "final"
RAW_COLUMNS = ["tenure", "montant", "frequence_rech", "revenue", "arpu_segment", "frequence", "data_volume",
               "on_net", "orange", "tigo", "regularity"]


class FinalPipeline:
    def __init__(self, which: str = "optimized"):
        cfg = json.loads((FINAL / "config.json").read_text())
        self.which = which
        self.features = cfg["optimized_features"] if which == "optimized" else cfg["baseline_features"]
        self.pre = joblib.load(FINAL / "preprocessor.joblib")
        self.models = joblib.load(FINAL / f"models_{'optimized' if which == 'optimized' else 'baseline'}.joblib")
        bg = RESULTS_DIR / "explain" / "background_unscaled.parquet"
        self.background = pd.read_parquet(bg) if bg.exists() else None
        self._expl = {k: shap.TreeExplainer(m) for k, m in self.models.items()}

    # -- inputs -------------------------------------------------------------------------------------
    @staticmethod
    def make_raw(values: dict) -> pd.DataFrame:
        row = {c: values.get(c, np.nan) for c in RAW_COLUMNS}
        if isinstance(row["tenure"], str):
            row["tenure"] = TENURE_ORDER.index(row["tenure"])
        return pd.DataFrame([row]).astype("float32")

    def units(self, raw: pd.DataFrame) -> pd.DataFrame:           # imputed, original units, model features only
        return self.pre.transform_unscaled(raw)[self.features]

    def scaled(self, raw: pd.DataFrame) -> pd.DataFrame:
        return self.pre.transform(raw)[self.features]

    def scale_units(self, U_sel: np.ndarray) -> np.ndarray:       # for LIME: original units -> model input
        cols = list(self.pre.feature_names_out_)
        full = np.tile(self.background[cols].median().to_numpy("float64"), (len(U_sel), 1))
        for j, f in enumerate(self.features):
            full[:, cols.index(f)] = U_sel[:, j]
        return self.pre.scaler_.transform(full)[:, [cols.index(f) for f in self.features]]

    # -- prediction ---------------------------------------------------------------------------------
    def proba_from_scaled(self, Z: np.ndarray) -> dict:
        p = {k: m.predict_proba(Z)[:, 1] for k, m in self.models.items()}
        p["ensemble"] = weighted_soft_vote(p)
        return p

    def predict(self, raw: pd.DataFrame) -> dict:
        return self.proba_from_scaled(self.scaled(raw).to_numpy())

    # -- SHAP ---------------------------------------------------------------------------------------
    def shap_values(self, Z: np.ndarray):
        tot = sum(ENSEMBLE_WEIGHTS[k] for k in self.models)
        sv, base = 0, 0
        for k, e in self._expl.items():
            v = e.shap_values(Z); v = v[1] if isinstance(v, list) else np.asarray(v)
            if v.ndim == 3: v = v[..., 1]
            b = np.ravel(e.expected_value)[-1]
            sv = sv + ENSEMBLE_WEIGHTS[k] * v; base = base + ENSEMBLE_WEIGHTS[k] * b
        return sv / tot, base / tot

    # -- LIME ---------------------------------------------------------------------------------------
    def lime(self, units_row: np.ndarray, num_samples=2000, seed=42):
        from lime.lime_tabular import LimeTabularExplainer
        train = self.background[self.features].to_numpy("float64")
        ex = LimeTabularExplainer(train, feature_names=self.features, class_names=["no churn", "churn"],
                                  discretize_continuous=True, mode="classification", random_state=seed)
        def fn(U):
            pe = self.proba_from_scaled(self.scale_units(U))["ensemble"]
            return np.column_stack([1 - pe, pe])
        e = ex.explain_instance(units_row, fn, num_features=len(self.features), num_samples=num_samples)
        return pd.DataFrame(e.as_list(), columns=["condition", "weight"]), float(e.predict_proba[1])


@st.cache_resource(max_entries=2)
def load_pipeline(which: str = "optimized") -> FinalPipeline:
    return FinalPipeline(which)
