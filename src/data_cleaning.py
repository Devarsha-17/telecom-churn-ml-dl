"""Stateless data-cleaning operations from Section 3.2.1 / 3.3 of the base paper.

Everything here is row-wise or column-wise and learns nothing from the data, so it is
safe to run once on the full dataset BEFORE any train/test or cross-validation split
without leaking information. Statistical steps (imputation, scaling, feature
selection, SMOTE) are NOT in this module; they are fitted on training folds only.

OFF_NET definition (paper Eq. 4):  off_net = tigo + orange
The paper does not say how missing values are handled in this sum, so the rule is
explicit and configurable:

  impute_then_sum   (DEFAULT, paper-literal order: Fig. 1 imputes before feature
                     engineering) tigo and orange are imputed separately inside each
                     training fold, then summed in raw units (before scaling).
  sum_min_count1    sum before imputation; NaN only if BOTH are missing.
  strict            sum before imputation; NaN if EITHER is missing.
"""
from __future__ import annotations

import pandas as pd

from .config import ID_COL, PAPER_DROP_COLUMNS, TARGET, TENURE_ORDER

OFFNET_RULES = {
    "impute_then_sum": "Impute tigo/orange separately (train folds only), then off_net = tigo + orange",
    "sum_min_count1": "off_net = tigo + orange before imputation; NaN only if both are NaN",
    "strict": "off_net = tigo + orange before imputation; NaN if either is NaN",
}
DEFAULT_OFFNET_RULE = "impute_then_sum"


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Lower-case/strip column names. Returns a new frame; the input is untouched."""
    return df.rename(columns=lambda c: str(c).strip().lower())


def encode_tenure(series: pd.Series) -> pd.Series:
    """Ordinal-encode TENURE with the fixed, data-independent order in TENURE_ORDER.

    Equivalent to sklearn OrdinalEncoder(categories=[TENURE_ORDER]) but stateless.
    Unknown categories become NaN (and would be imputed later).
    """
    mapping = {c: i for i, c in enumerate(TENURE_ORDER)}
    return series.astype("object").map(mapping).astype("float32")


def drop_paper_columns(df: pd.DataFrame, columns=PAPER_DROP_COLUMNS):
    """Drop the paper's columns where present. Returns (frame, report)."""
    present = [c for c in columns if c in df.columns]
    absent = [c for c in columns if c not in df.columns]
    return df.drop(columns=present), {"dropped": present, "not_present": absent}


def compute_off_net(orange: pd.Series, tigo: pd.Series, rule: str) -> pd.Series:
    """off_net = tigo + orange under an explicit missing-value rule."""
    if rule not in OFFNET_RULES:
        raise ValueError(f"Unknown off_net rule {rule!r}; choose from {list(OFFNET_RULES)}")
    if rule == "sum_min_count1":
        out = pd.concat([orange, tigo], axis=1).sum(axis=1, min_count=1)
    else:  # 'strict', or 'impute_then_sum' (inputs already imputed -> plain sum)
        out = orange + tigo
    return out.astype("float32").rename("off_net")


def apply_off_net(df: pd.DataFrame, rule: str = DEFAULT_OFFNET_RULE) -> pd.DataFrame:
    """Replace orange + tigo by off_net (paper Eq. 4). Returns a new frame."""
    if not {"orange", "tigo"} <= set(df.columns):
        raise KeyError("orange and tigo must both be present to build off_net")
    out = df.drop(columns=["orange", "tigo"]).copy()
    out["off_net"] = compute_off_net(df["orange"], df["tigo"], rule).values
    return out


def clean_dataset(raw: pd.DataFrame):
    """Apply the paper's stateless cleaning to a raw frame.

    Steps: lower-case names -> drop paper columns (incl. user_id) -> ordinal-encode
    tenure -> float32 numerics. orange and tigo are KEPT (the paper's "11 features");
    use apply_off_net() at the point dictated by the chosen off_net rule.
    Returns (cleaned_frame, report).
    """
    df = standardize_columns(raw)
    n_in = df.shape[1]
    df, drop_report = drop_paper_columns(df)
    if "tenure" in df.columns:
        df["tenure"] = encode_tenure(df["tenure"])
    for c in df.columns:
        if c != TARGET and pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype("float32")
    df[TARGET] = df[TARGET].astype("int8")
    features = [c for c in df.columns if c != TARGET]
    report = {
        "columns_in": n_in,
        **drop_report,
        "id_column_removed": ID_COL in drop_report["dropped"],
        "tenure_order": TENURE_ORDER,
        "features_after_cleaning": features,
        "n_features_after_cleaning": len(features),
        "target": TARGET,
        "rows": int(len(df)),
    }
    return df, report


def sample_stratified(df: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    """Stratified development sample (keeps the churn ratio). Always label as sampled."""
    if n >= len(df):
        return df
    frac = n / len(df)
    return (df.groupby(TARGET, group_keys=False, observed=True)
              .sample(frac=frac, random_state=seed)
              .sample(frac=1.0, random_state=seed).reset_index(drop=True))
