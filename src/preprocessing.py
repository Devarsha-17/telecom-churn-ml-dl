"""Leakage-safe preprocessing following the base paper (Sections 3.2.3, 3.2.4, 3.3).

ChurnPreprocessor.fit() learns ONLY from the training data it is given (imputation
model, clipping bounds, scaler statistics). transform() applies those frozen
statistics to any other data (validation fold, holdout, a single customer).

Paper order is preserved: Bayesian-Ridge iterative imputation -> integer rounding ->
off_net -> sequential scaling (Robust -> Standard -> MinMax).
Documented choices where the paper is silent:
  * imputed (never observed) values are clipped to the training-data [min, max] of each column;
  * off_net (rule 'impute_then_sum') is summed in raw units, before scaling.
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from .config import RANDOM_STATE
from .data_cleaning import DEFAULT_OFFNET_RULE, OFFNET_RULES, apply_off_net

SCALINGS = ("sequential", "standard", "none")


def make_scaler(kind: str):
    if kind == "sequential":   # paper: Robust -> Standard -> MinMax
        return make_pipeline(RobustScaler(), StandardScaler(), MinMaxScaler())
    if kind == "standard":     # comparison baseline: StandardScaler only
        return StandardScaler()
    if kind == "none":
        return None
    raise ValueError(f"scaling must be one of {SCALINGS}")


class ChurnPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, offnet_rule=DEFAULT_OFFNET_RULE, scaling="sequential", max_iter=20,
                 tol=1e-5, round_integers=True, random_state=RANDOM_STATE):
        self.offnet_rule = offnet_rule
        self.scaling = scaling
        self.max_iter = max_iter
        self.tol = tol
        self.round_integers = round_integers
        self.random_state = random_state

    # -- helpers -----------------------------------------------------------------------
    def _early_offnet(self, X):
        return X if self.offnet_rule == "impute_then_sum" else apply_off_net(X, self.offnet_rule)

    def _impute(self, X):
        out = pd.DataFrame(self.imputer_.transform(X.to_numpy("float64")), columns=X.columns, index=X.index)
        if self.round_integers:
            out = out.round()
        out = out.clip(self.clip_min_, self.clip_max_, axis=1)
        return out.where(X.isna(), X.astype("float64"))  # observed values are never altered

    def _late_offnet(self, X):
        return apply_off_net(X, self.offnet_rule) if self.offnet_rule == "impute_then_sum" else X

    # -- sklearn API -------------------------------------------------------------------
    def fit(self, X: pd.DataFrame, y=None):
        if self.offnet_rule not in OFFNET_RULES:
            raise ValueError(f"offnet_rule must be one of {list(OFFNET_RULES)}")
        t0 = time.time()
        X = self._early_offnet(X)
        self.input_columns_ = list(X.columns)
        self.clip_min_, self.clip_max_ = X.min(), X.max()          # observed, train only
        self.missing_rate_train_ = X.isna().mean()
        self.imputer_ = IterativeImputer(BayesianRidge(), initial_strategy="median", max_iter=self.max_iter,
                                         tol=self.tol, random_state=self.random_state)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # ConvergenceWarning is recorded below instead
            self.imputer_.fit(X.to_numpy("float64"))
        self.n_iter_ = int(self.imputer_.n_iter_)
        Z = self._late_offnet(self._impute(X))
        self.feature_names_out_ = list(Z.columns)
        self.scaler_ = make_scaler(self.scaling)
        if self.scaler_ is not None:
            self.scaler_.fit(Z.to_numpy("float64"))
        self.fit_seconds_ = round(time.time() - t0, 2)
        return self

    def transform_unscaled(self, X: pd.DataFrame) -> pd.DataFrame:
        """Imputed (+ off_net) data in original units; used by SHAP/LIME/permutation reporting."""
        return self._late_offnet(self._impute(self._early_offnet(X)))

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        Z = self.transform_unscaled(X)
        if self.scaler_ is None:
            return Z.astype("float32")
        return pd.DataFrame(self.scaler_.transform(Z.to_numpy("float64")), columns=Z.columns,
                            index=Z.index).astype("float32")

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_out_)
