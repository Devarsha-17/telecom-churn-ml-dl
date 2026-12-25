import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.preprocessing import ChurnPreprocessor

COLS = ["tenure", "montant", "frequence_rech", "revenue", "arpu_segment", "frequence",
        "data_volume", "on_net", "orange", "tigo", "regularity"]


def make(n=600, seed=0, miss=0.3):
    rng = np.random.default_rng(seed)
    base = rng.gamma(2.0, 50.0, size=(n, len(COLS))).round()
    base[:, 0] = rng.integers(0, 8, n)
    X = pd.DataFrame(base, columns=COLS)
    m = rng.random(X.shape) < miss
    m[:, 0] = False
    m[:, -1] = False
    return X.mask(m).astype("float32")


@pytest.mark.parametrize("rule", ["impute_then_sum", "sum_min_count1", "strict"])
def test_no_nan_and_ten_features(rule):
    X = make()
    p = ChurnPreprocessor(offnet_rule=rule, max_iter=5).fit(X)
    Z = p.transform(X)
    assert Z.shape == (600, 10) and not Z.isna().any().any()
    assert "off_net" in Z and "orange" not in Z and "tigo" not in Z


def test_sequential_scaling_range_on_train_and_frozen_on_new_data():
    Xtr, Xte = make(seed=1), make(seed=2)
    Xte["montant"] = Xte["montant"] * 100  # shifted distribution
    p = ChurnPreprocessor(max_iter=5).fit(Xtr)
    Ztr, Zte = p.transform(Xtr), p.transform(Xte)
    assert Ztr.min().min() >= -1e-6 and Ztr.max().max() <= 1 + 1e-6
    # clip bounds are TRAIN-only, so extreme test values are bounded by train max after imputation only if missing;
    # observed test values above the train max are untouched and may exceed 1 -> proves no re-fitting on test
    assert Zte["montant"].max() > 1.0


def test_off_net_is_sum_of_imputed_units():
    X = make()
    p = ChurnPreprocessor(max_iter=5, scaling="none").fit(X)
    U = p.transform_unscaled(X)
    ref = p._impute(X)
    assert np.allclose(U["off_net"], ref["orange"] + ref["tigo"])


def test_fit_uses_only_given_data():
    Xtr, Xte = make(seed=3), make(seed=4)
    p1 = ChurnPreprocessor(max_iter=5).fit(Xtr)
    a = p1.transform(Xtr)
    _ = p1.transform(Xte)               # transforming other data must not change learned state
    b = p1.transform(Xtr)
    pd.testing.assert_frame_equal(a, b)


def test_observed_values_preserved():
    X = make()
    U = ChurnPreprocessor(max_iter=5, scaling="none", offnet_rule="sum_min_count1").fit(X).transform_unscaled(X)
    ok = X["montant"].notna()
    assert (U.loc[ok, "montant"].to_numpy() == X.loc[ok, "montant"].to_numpy()).all()


def test_standard_and_none_scaling_run():
    X = make()
    for s in ("standard", "none"):
        Z = ChurnPreprocessor(max_iter=3, scaling=s).fit_transform(X)
        assert Z.shape[1] == 10
    with pytest.raises(ValueError):
        ChurnPreprocessor(scaling="bad").fit(X)
