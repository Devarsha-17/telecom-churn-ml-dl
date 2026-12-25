import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.cv import build_folds, eval_subset, fold_importances, split_dev_holdout
from tests.test_preprocessing import make


def toy(n=1200):
    X = make(n, seed=5, miss=0.2)
    y = pd.Series((X["regularity"].fillna(0) + X["montant"].fillna(0) * 0.3 + np.random.default_rng(1).normal(0, 30, n) > 90).astype(int))
    return X, y


def test_folds_disjoint_same_and_train_only_scaling():
    X, y = toy()
    folds = build_folds(X, y, n_splits=3)
    assert len(folds) == 3
    allval = np.concatenate([f["val_idx"] for f in folds]); assert len(set(allval)) == len(X)
    for f in folds:
        assert not set(f["train_idx"]) & set(f["val_idx"])
        Ztr, Zva = f["scaled"]["sequential"]
        assert Ztr.min().min() >= -1e-6 and Ztr.max().max() <= 1 + 1e-6      # fitted on train


def test_eval_and_importances_run():
    X, y = toy(); f = build_folds(X, y, n_splits=3)[0]
    feats = ["montant", "regularity", "revenue"]
    m, p = eval_subset(f, feats)
    assert m["n_features"] == 3 and 0 <= m["pr_auc"] <= 1 and len(p) == len(f["yva"])
    imp = fold_importances(f, features=["montant", "frequence", "regularity", "revenue", "on_net"], shap_rows=300)
    assert set(imp.perm_rank) == {1, 2, 3, 4, 5} and imp.shap_mean_abs.ge(0).all()


def test_dev_holdout_disjoint_stratified():
    y = pd.Series([1] * 200 + [0] * 800)
    d, h = split_dev_holdout(y)
    assert not set(d) & set(h) and len(d) + len(h) == 1000 and abs(y.iloc[h].mean() - 0.2) < 0.01
