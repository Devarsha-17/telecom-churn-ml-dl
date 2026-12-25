import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PAPER_DROP_COLUMNS, RAW_CSV, TENURE_ORDER
from src.data_cleaning import (apply_off_net, clean_dataset, compute_off_net, encode_tenure,
                               sample_stratified, standardize_columns)
from src.data_loader import load_raw

RAW_COLS = ["user_id", "REGION", "TENURE", "MONTANT", "FREQUENCE_RECH", "REVENUE", "ARPU_SEGMENT",
            "FREQUENCE", "DATA_VOLUME", "ON_NET", "ORANGE", "TIGO", "ZONE1", "ZONE2", "MRG",
            "REGULARITY", "TOP_PACK", "FREQ_TOP_PACK", "CHURN"]


def toy(n=8):
    rng = np.random.default_rng(0)
    d = {c: rng.integers(1, 50, n).astype(float) for c in RAW_COLS}
    d["user_id"] = [f"u{i}" for i in range(n)]
    d["REGION"] = ["DAKAR"] * n
    d["TENURE"] = (TENURE_ORDER * 2)[:n]
    d["MRG"] = ["NO"] * n
    d["TOP_PACK"] = ["p"] * n
    d["CHURN"] = [0, 1] * (n // 2)
    d["ORANGE"] = [1.0, np.nan, 3.0, np.nan] * (n // 4)
    d["TIGO"] = [10.0, 20.0, np.nan, np.nan] * (n // 4)
    return pd.DataFrame(d)


def test_raw_not_mutated():
    raw = toy(); before = raw.copy(deep=True)
    clean_dataset(raw)
    pd.testing.assert_frame_equal(raw, before)


def test_paper_columns_dropped_and_11_features():
    df, rep = clean_dataset(toy())
    assert set(rep["dropped"]) == set(PAPER_DROP_COLUMNS)
    assert not set(PAPER_DROP_COLUMNS) & set(df.columns)
    assert rep["n_features_after_cleaning"] == 11 and rep["id_column_removed"]
    assert "orange" in df and "tigo" in df and "tenure" in df and "churn" in df


def test_missing_columns_tolerated():
    raw = toy().drop(columns=["ZONE1", "TOP_PACK"])
    df, rep = clean_dataset(raw)
    assert set(rep["not_present"]) == {"zone1", "top_pack"}
    assert df.shape[1] == 12


def test_tenure_ordinal_is_ordered_and_unknown_is_nan():
    enc = encode_tenure(pd.Series(TENURE_ORDER + ["???", None]))
    assert enc.iloc[:8].tolist() == list(range(8))
    assert enc.iloc[8:].isna().all()


def test_off_net_rules_nan_semantics():
    o = pd.Series([1.0, np.nan, 3.0, np.nan]); t = pd.Series([10.0, 20.0, np.nan, np.nan])
    strict = compute_off_net(o, t, "strict")
    m1 = compute_off_net(o, t, "sum_min_count1")
    assert strict.isna().tolist() == [False, True, True, True] and strict[0] == 11
    assert m1.isna().tolist() == [False, False, False, True]
    assert m1.iloc[1] == 20 and m1.iloc[2] == 3
    with pytest.raises(ValueError):
        compute_off_net(o, t, "bogus")


def test_apply_off_net_replaces_columns():
    df, _ = clean_dataset(toy())
    out = apply_off_net(df.fillna(0), "impute_then_sum")
    assert "orange" not in out and "tigo" not in out and "off_net" in out
    assert out.shape[1] == df.shape[1] - 1
    assert (out["off_net"].values == (df["orange"].fillna(0) + df["tigo"].fillna(0)).values).all()


def test_sample_stratified_keeps_ratio():
    df = pd.DataFrame({"churn": [1] * 200 + [0] * 800, "x": range(1000)})
    s = sample_stratified(df, 100)
    assert len(s) == 100 and abs(s.churn.mean() - 0.2) < 0.02


@pytest.mark.skipif(not Path(RAW_CSV).exists(), reason="raw CSV not available")
def test_real_csv_head_matches_paper_structure():
    raw = load_raw(nrows=20000)
    assert raw.shape[1] == 19
    df, rep = clean_dataset(raw)
    assert rep["n_features_after_cleaning"] == 11 and rep["id_column_removed"]
    assert apply_off_net(df.fillna(0)).shape[1] - 1 == 10
