"""XGBoost / CatBoost / LightGBM, SMOTE and weighted soft voting (paper Sections 3.6-3.7).

PAPER_PARAMS are the final hyper-parameters the paper reports in Table 7 (reference settings).
Our own RandomizedSearchCV (tune_model) searches a grid around them; SMOTE runs INSIDE the CV
folds through an imblearn Pipeline, so no synthetic sample ever leaks into validation data.
"""
from __future__ import annotations

import time

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from xgboost import XGBClassifier

from .config import PAPER_REFERENCE as REF, RANDOM_STATE

MODEL_NAMES = ["xgboost", "catboost", "lightgbm"]
ENSEMBLE_WEIGHTS = dict(REF["ensemble_weights"])          # xgboost 2, catboost 1, lightgbm 3

PAPER_PARAMS = {  # paper Table 7
    "xgboost": dict(subsample=0.8, reg_lambda=0, reg_alpha=0.1, n_estimators=300, max_depth=6,
                    learning_rate=0.1, gamma=1, colsample_bytree=1.0),
    "catboost": dict(random_strength=1, learning_rate=0.1, l2_leaf_reg=5, iterations=300, depth=3,
                     colsample_bylevel=1.0, bagging_temperature=1),
    "lightgbm": dict(subsample=0.8, reg_lambda=0, reg_alpha=0, n_estimators=200, min_split_gain=1,
                     max_depth=6, learning_rate=0.1, colsample_bytree=1.0),
}
PARAM_GRIDS = {  # search space (the paper does not publish its grid; these contain its Table 7 values)
    "xgboost": dict(n_estimators=[100, 200, 300], max_depth=[3, 6, 9], learning_rate=[0.05, 0.1, 0.2],
                    subsample=[0.8, 1.0], gamma=[0, 1], reg_alpha=[0, 0.1], reg_lambda=[0, 1], colsample_bytree=[0.8, 1.0]),
    "catboost": dict(iterations=[100, 200, 300], depth=[3, 6, 9], learning_rate=[0.05, 0.1, 0.2],
                     l2_leaf_reg=[1, 5, 9], random_strength=[1, 2], bagging_temperature=[0, 1]),
    "lightgbm": dict(n_estimators=[100, 200, 300], max_depth=[3, 6, 9], learning_rate=[0.05, 0.1, 0.2],
                     subsample=[0.8, 1.0], min_split_gain=[0, 1], reg_alpha=[0, 0.1], reg_lambda=[0, 1],
                     colsample_bytree=[0.8, 1.0]),
}


def build_model(name: str, params: dict | None = None, n_jobs: int = 1):
    p = dict(PAPER_PARAMS[name] if params is None else params)
    if name == "xgboost":
        return XGBClassifier(**p, n_jobs=n_jobs, random_state=RANDOM_STATE, eval_metric="logloss", tree_method="hist")
    if name == "catboost":
        return CatBoostClassifier(**p, thread_count=n_jobs, random_seed=RANDOM_STATE, verbose=0, allow_writing_files=False)
    if name == "lightgbm":
        return LGBMClassifier(**p, subsample_freq=1 if p.get("subsample", 1.0) < 1 else 0, n_jobs=n_jobs,
                              random_state=RANDOM_STATE, verbose=-1)
    raise ValueError(f"unknown model {name!r}")


def make_smote():
    s = REF["smote"]
    return SMOTE(sampling_strategy=s["sampling_strategy"], k_neighbors=s["k_neighbors"], random_state=s["random_state"])


def apply_smote(X, y):
    """SMOTE for TRAINING data only (paper: sampling_strategy 0.5 -> minority = 50% of majority)."""
    counts = np.bincount(np.asarray(y).astype(int))
    if counts.min() / counts.max() >= REF["smote"]["sampling_strategy"]:   # already at/above target ratio
        return X, y
    return make_smote().fit_resample(X, y)


def tune_model(name, X, y, n_iter=6, cv=3, scoring="f1", use_smote=True):
    """RandomizedSearchCV; SMOTE is inside the pipeline so it is re-fitted on each inner training fold."""
    est = build_model(name, params={})
    pipe = ImbPipeline([("smote", make_smote()), ("m", est)]) if use_smote else ImbPipeline([("m", est)])
    grid = {f"m__{k}": v for k, v in PARAM_GRIDS[name].items()}
    rs = RandomizedSearchCV(pipe, grid, n_iter=n_iter, cv=StratifiedKFold(cv, shuffle=True, random_state=RANDOM_STATE),
                            scoring=scoring, random_state=RANDOM_STATE, n_jobs=1, refit=False)
    t = time.time(); rs.fit(X, y)
    best = {k[3:]: v for k, v in rs.best_params_.items()}
    return best, dict(best_cv_score=float(rs.best_score_), n_iter=n_iter, cv=cv, scoring=scoring,
                      seconds=round(time.time() - t, 1))


def weighted_soft_vote(probas: dict, weights: dict | None = None):
    """P = (w1*P_xgb + w2*P_cat + w3*P_lgbm) / (w1+w2+w3)   (paper Eq. 8)."""
    w = weights or ENSEMBLE_WEIGHTS
    tot = sum(w[k] for k in probas)
    return sum(w[k] * np.asarray(probas[k]) for k in probas) / tot


def classification_metrics(y_true, proba, threshold=0.5) -> dict:
    y_true = np.asarray(y_true); pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return dict(accuracy=accuracy_score(y_true, pred), precision=precision_score(y_true, pred, zero_division=0),
                recall=recall_score(y_true, pred), f1=f1_score(y_true, pred),
                roc_auc=roc_auc_score(y_true, proba), pr_auc=average_precision_score(y_true, proba),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def fit_models(X, y, params: dict | None = None, use_smote=True, names=MODEL_NAMES):
    """Fit each model on (optionally SMOTE-balanced) TRAINING data. Returns (models, train_seconds, n_train_used)."""
    n_before = len(y)
    if use_smote:
        X, y = apply_smote(X, y)
    models, secs = {}, {}
    for n in names:
        t = time.time(); m = build_model(n, (params or {}).get(n)); m.fit(X, y)
        models[n], secs[n] = m, round(time.time() - t, 3)
    return models, secs, dict(n_before_smote=n_before, n_after_smote=len(y))


def predict_all(models, X):
    probas, secs = {}, {}
    for n, m in models.items():
        t = time.time(); probas[n] = m.predict_proba(X)[:, 1]; secs[n] = round(time.time() - t, 3)
    t = time.time(); probas["ensemble"] = weighted_soft_vote({k: probas[k] for k in models}); secs["ensemble"] = round(time.time() - t, 4)
    return probas, secs
