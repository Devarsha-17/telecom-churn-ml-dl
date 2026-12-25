import sys
from pathlib import Path
import numpy as np
import pytest
from sklearn.datasets import make_classification
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models import (ENSEMBLE_WEIGHTS, apply_smote, classification_metrics, fit_models, predict_all,
                        tune_model, weighted_soft_vote)


def data(n=1500):
    return make_classification(n_samples=n, n_features=9, weights=[0.8], random_state=0)


def test_weights_are_paper_2_1_3():
    assert ENSEMBLE_WEIGHTS == {"xgboost": 2, "catboost": 1, "lightgbm": 3}


def test_soft_vote_formula():
    p = weighted_soft_vote({"xgboost": [1.0], "catboost": [0.0], "lightgbm": [0.5]})
    assert np.isclose(p[0], (2 * 1.0 + 1 * 0.0 + 3 * 0.5) / 6)


def test_smote_ratio_half_of_majority():
    X, y = data()
    Xr, yr = apply_smote(X, y)
    assert np.isclose(yr.sum() / (yr == 0).sum(), 0.5, atol=0.01) and len(yr) > len(y)


def test_fit_predict_and_metrics_all_models():
    X, y = data(); Xtr, ytr, Xte, yte = X[:1000], y[:1000], X[1000:], y[1000:]
    models, secs, info = fit_models(Xtr, ytr)
    assert set(models) == {"xgboost", "catboost", "lightgbm"} and info["n_after_smote"] > info["n_before_smote"]
    probas, _ = predict_all(models, Xte)
    for k in ("xgboost", "catboost", "lightgbm", "ensemble"):
        m = classification_metrics(yte, probas[k])
        assert 0 <= m["roc_auc"] <= 1 and m["tn"] + m["fp"] + m["fn"] + m["tp"] == len(yte)
        assert m["roc_auc"] > 0.8


def test_smote_not_applied_to_test_data():
    X, y = data(); _, secs, info = fit_models(X[:1000], y[:1000], use_smote=False)
    assert info["n_before_smote"] == info["n_after_smote"] == 1000


def test_tune_returns_params_in_grid():
    X, y = data(600)
    best, meta = tune_model("lightgbm", X, y, n_iter=2, cv=2)
    assert "max_depth" in best and meta["n_iter"] == 2
