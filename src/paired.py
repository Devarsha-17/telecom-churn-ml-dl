"""Shared contract for the two deployed pipelines and paired outcome analysis."""
from dataclasses import asdict, dataclass
from time import perf_counter_ns

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)

from .config import ROOT, RESULTS_DIR

DATA = ROOT / "data/processed/cleaned_sample_200000.parquet"
SPLITS = RESULTS_DIR / "feature_optimization"
RUN = RESULTS_DIR / "paired_comparison"
DL_FILE = ROOT / "models/deep_mlp/pipeline.joblib"
ML = "Optimized ML ensemble"
DL = "Deep neural network"
MODELS = (ML, DL)
QUALITY = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "Average precision"]


@dataclass(frozen=True)
class Prediction:
    model: str
    prediction: str
    churn_probability: float
    inference_ms: float


def predict_pair(raw, ensemble, network):
    """Identical numeric raw frame for both pipelines. Include preprocessing in latency."""
    results = []
    for name in MODELS:
        start = perf_counter_ns()
        p = (ensemble.predict(raw)["ensemble"][0] if name == ML
             else network.predict_proba(raw)[:, 1][0])
        elapsed = (perf_counter_ns() - start) / 1e6
        if not np.isfinite(p) or not 0 <= p <= 1:
            raise ValueError(f"Invalid probability from {name}")
        results.append(asdict(Prediction(name, "Churn" if p >= .5 else "No churn", float(p), elapsed)))
    return pd.DataFrame(results)


def metrics(y, probabilities):
    pred = probabilities >= .5
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(zip(QUALITY, [
        accuracy_score(y, pred), precision_score(y, pred, zero_division=0),
        recall_score(y, pred), f1_score(y, pred, zero_division=0),
        roc_auc_score(y, probabilities), average_precision_score(y, probabilities),
    ]), Brier=brier_score_loss(y, probabilities), TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp))


def outcomes(y, ml, dl):
    m, d = ml >= .5, dl >= .5
    return np.select([(m == y) & (d == y), (m != y) & (d != y), m == y],
                     ["Both correct", "Both wrong", "Only ML correct"], default="Only DL correct")


def paired_intervals(y, ml, dl):
    """Bootstrap customers in pairs, within each outcome class; sample sufficient counts."""
    rng = np.random.default_rng(42)
    codes = 2 * (ml >= .5).astype(int) + (dl >= .5).astype(int)
    draws = []
    for label in [0, 1]:
        freq = np.bincount(codes[y == label], minlength=4)
        draws.append(rng.multinomial(freq.sum(), freq / freq.sum(), size=2000))
    neg, pos = draws
    def statistics(cols):
        tp = pos[:, cols].sum(axis=1)
        fp = neg[:, cols].sum(axis=1)
        fn = pos.sum(axis=1) - tp
        return np.array([(tp + neg.sum(axis=1) - fp) / len(y),
                         tp / pos.sum(axis=1), 2 * tp / (2 * tp + fp + fn)])
    diffs = statistics([1, 3]) - statistics([2, 3])
    bounds = np.quantile(diffs, [.025, .975], axis=1)
    return pd.DataFrame({"Metric": ["Accuracy", "Recall", "F1"],
                         "Lower (DL − ML)": bounds[0], "Upper (DL − ML)": bounds[1]})
