"""Rescore every held-out row, validate class decisions, then benchmark warmed single-row calls."""
import platform
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.explain import load_pipeline
from src.paired import DATA, DL_FILE, RUN, predict_pair


def verify():
    cases = pd.read_parquet(RUN / "cases.parquet")
    sample = pd.read_parquet(DATA).iloc[cases.row]
    np.testing.assert_array_equal(sample.churn, cases.actual)
    x = sample.drop(columns="churn")
    ensemble = load_pipeline("optimized")
    network = joblib.load(DL_FILE)
    for scores, saved in [(ensemble.predict(x)["ensemble"], cases.ml_p),
                          (network.predict_proba(x)[:, 1], cases.dl_p)]:
        np.testing.assert_allclose(scores, saved, atol=1e-6, rtol=0)
        np.testing.assert_array_equal(scores >= .5, saved >= .5)
    # Fixed seeded sample. Preload both models and discard the warmup before timing.
    sample_indices = np.random.default_rng(42).choice(len(x), 100, replace=False)
    predict_pair(x.iloc[[0]], ensemble, network)
    timings = pd.concat([predict_pair(x.iloc[[j]], ensemble, network) for j in sample_indices])
    stats = timings.groupby("model").inference_ms.agg(
        median_ms="median", p95_ms=lambda series: series.quantile(.95)).reset_index()
    stats.to_csv(RUN / "latency.csv", index=False)
    print(stats.to_string(index=False))
    print(f"Verified both pipelines on all {len(x):,} holdout rows.")
    print(platform.platform(), platform.python_version())


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        verify()
