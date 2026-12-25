"""Leakage-safe stratified K-fold machinery shared by all feature-optimization experiments.

For every fold the preprocessor (imputation incl. rounding/clipping) is fitted on the TRAINING part only,
and scalers are fitted on the training part only. Feature subsets are chosen as column selections AFTER
preprocessing: the imputer always sees all candidate columns of the training fold, so a subset never
changes what the imputer learns. SMOTE is applied to the training part only, inside each evaluation.
"""
from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold, train_test_split

from .config import PAPER_SELECTED_9, RANDOM_STATE, TARGET
from .models import (apply_smote, build_model, classification_metrics, fit_models, predict_all)
from .preprocessing import ChurnPreprocessor, make_scaler

N_SPLITS = 5


def split_dev_holdout(y: pd.Series, holdout=0.2, seed=RANDOM_STATE):
    idx = np.arange(len(y))
    dev, hold = train_test_split(idx, test_size=holdout, stratify=y.values, random_state=seed)
    return np.sort(dev), np.sort(hold)


def build_folds(X: pd.DataFrame, y: pd.Series, n_splits=N_SPLITS, cache: Path | None = None, seed=RANDOM_STATE):
    """Same folds for every candidate. Each fold stores unscaled imputed data plus scaled variants (train-fit)."""
    if cache and Path(cache).exists():
        return joblib.load(cache)
    skf = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    folds = []
    for k, (tr, va) in enumerate(skf.split(X, y)):
        t = time.time()
        pre = ChurnPreprocessor(scaling="none").fit(X.iloc[tr])
        Utr, Uva = pre.transform_unscaled(X.iloc[tr]), pre.transform_unscaled(X.iloc[va])
        f = dict(fold=k, train_idx=tr, val_idx=va, ytr=y.iloc[tr].to_numpy(), yva=y.iloc[va].to_numpy(),
                 imputer_iterations=pre.n_iter_, features=list(Utr.columns), scaled={})
        for kind in ("sequential", "standard"):
            sc = make_scaler(kind).fit(Utr.to_numpy("float64"))
            f["scaled"][kind] = (pd.DataFrame(sc.transform(Utr.to_numpy("float64")), columns=Utr.columns).astype("float32"),
                                 pd.DataFrame(sc.transform(Uva.to_numpy("float64")), columns=Uva.columns).astype("float32"))
        f["prep_seconds"] = round(time.time() - t, 1)
        folds.append(f)
        print(f"fold {k}: train {len(tr):,} val {len(va):,} prep {f['prep_seconds']}s", flush=True)
    if cache:
        joblib.dump(folds, cache)
    return folds


def eval_subset(fold, features, names=("lightgbm",), use_smote=True, scaling="sequential", params=None):
    """Fit on the fold's training part, evaluate on its untouched validation part."""
    Ztr, Zva = fold["scaled"][scaling]
    Xtr, Xva = Ztr[list(features)].to_numpy(), Zva[list(features)].to_numpy()
    models, tsec, info = fit_models(Xtr, fold["ytr"], params, use_smote=use_smote, names=list(names))
    probas, psec = predict_all(models, Xva)
    key = "ensemble"
    m = classification_metrics(fold["yva"], probas[key])
    m.update(train_seconds=round(sum(tsec.values()), 3), predict_seconds=round(sum(v for k, v in psec.items() if k != "ensemble") + psec["ensemble"], 4),
             n_features=len(features), n_train=info["n_after_smote"])
    return m, probas[key]


def fold_importances(fold, features=PAPER_SELECTED_9, seed=RANDOM_STATE, n_repeats=3, shap_rows=5000):
    """Permutation importance (validation PR-AUC drop) and mean |SHAP| computed from the fold's TRAINING part only,
    using an inner 75/25 split. Nothing from the outer validation fold is used."""
    Ztr, _ = fold["scaled"]["sequential"]
    X, y = Ztr[list(features)].to_numpy(), fold["ytr"]
    itr, iva = train_test_split(np.arange(len(y)), test_size=0.25, stratify=y, random_state=seed)
    Xs, ys = apply_smote(X[itr], y[itr])
    m = build_model("lightgbm"); m.fit(Xs, ys)
    pi = permutation_importance(m, X[iva], y[iva], scoring="average_precision", n_repeats=n_repeats,
                                random_state=seed, n_jobs=1)
    rng = np.random.RandomState(seed)
    sub = rng.choice(len(iva), size=min(shap_rows, len(iva)), replace=False)
    sv = shap.TreeExplainer(m).shap_values(X[iva][sub])
    sv = sv[1] if isinstance(sv, list) else np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[..., 1]
    df = pd.DataFrame({"feature": list(features), "perm_importance": pi.importances_mean, "perm_std": pi.importances_std,
                       "shap_mean_abs": np.abs(sv).mean(axis=0)})
    df["perm_rank"] = df.perm_importance.rank(ascending=False, method="first").astype(int)
    df["shap_rank"] = df.shap_mean_abs.rank(ascending=False, method="first").astype(int)
    df.insert(0, "fold", fold["fold"])
    return df
