"""Train the neural pipeline using only development rows and pair it with archived ML scores."""
import copy
import hashlib
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ROOT
from src.paired import DATA, DL, DL_FILE, ML, RUN, SPLITS, metrics, outcomes, paired_intervals


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train(x, y, dev):
    fit, val = train_test_split(dev, test_size=.1, stratify=y[dev], random_state=42)
    prep = Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                     ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                     ("scale", StandardScaler())])
    start = perf_counter()
    a = prep.fit_transform(x.iloc[fit])
    b = prep.transform(x.iloc[val])
    prep_seconds = perf_counter() - start
    model = MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
                          batch_size=512, random_state=42)
    best, best_loss, history = None, np.inf, []
    start = perf_counter()
    for epoch in range(1, 41):
        model.partial_fit(a, y[fit], classes=np.array([0, 1]))
        loss = log_loss(y[val], model.predict_proba(b)[:, 1])
        history.append(float(loss))
        if loss < best_loss - 1e-4:
            best, best_loss, best_epoch = copy.deepcopy(model), loss, epoch
        if epoch - best_epoch >= 5:
            break
    seconds = perf_counter() - start
    return Pipeline([("prepare", prep), ("mlp", best)]), dict(
        training_rows=len(fit), validation_rows=len(val), max_epochs=40, best_epoch=best_epoch,
        val_log_loss=history, model_fit_and_validation_s=seconds, preprocessing_s=prep_seconds)


def main():
    data = pd.read_parquet(DATA)
    x, y = data.drop(columns="churn"), data.churn.to_numpy()
    dev, hold = (np.load(SPLITS / n) for n in ["dev_idx.npy", "holdout_idx.npy"])
    if not np.array_equal(np.sort(np.r_[dev, hold]), np.arange(len(data))):
        raise ValueError("Split files must partition the sample without overlap or duplication")
    if not np.array_equal(np.unique(y), [0, 1]) or (x.min() < 0).any():
        raise ValueError("Unexpected target labels or negative raw input")
    archive = pd.read_parquet(SPLITS / "holdout_proba_optimized.parquet")
    if not np.array_equal(archive.y_true, y[hold]):
        raise ValueError("Archived ML targets disagree with holdout row order")
    with threadpool_limits(limits=1):
        network, info = train(x, y, dev)
        dl = network.predict_proba(x.iloc[hold])[:, 1]
    ml = archive.ensemble.to_numpy()
    DL_FILE.parent.mkdir(parents=True, exist_ok=True)
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "latency.csv").unlink(missing_ok=True)
    joblib.dump(network, DL_FILE, compress=3)
    model_dir = ROOT / "models/final"
    size_ml = sum((model_dir / n).stat().st_size for n in
                  ["preprocessor.joblib", "models_optimized.joblib", "config.json"])
    upstream = pd.read_csv(SPLITS / "holdout_metrics.csv").set_index("config").loc["optimized"]
    rows = [dict(Model=ML, **metrics(y[hold], ml), pipeline_bytes=size_ml,
                 training_seconds=upstream.train_seconds),
            dict(Model=DL, **metrics(y[hold], dl), pipeline_bytes=DL_FILE.stat().st_size,
                 training_seconds=info["model_fit_and_validation_s"])]
    pd.DataFrame(rows).to_csv(RUN / "metrics.csv", index=False)
    pd.DataFrame({"row": hold, "actual": y[hold], "ml_p": ml, "dl_p": dl,
                  "outcome": outcomes(y[hold], ml, dl)}).to_parquet(RUN / "cases.parquet", index=False)
    paired_intervals(y[hold], ml, dl).to_csv(RUN / "paired_intervals.csv", index=False)
    info.update(holdout_rows=len(hold), features=list(x.columns), seed=42, threshold=.5,
                python=platform.python_version(), sklearn=sklearn.__version__,
                upstream_commit="a35425d79632fce3554079177fc83b33c8fa5de3",
                sha256={p.name: sha(p) for p in [DATA, SPLITS / "dev_idx.npy", SPLITS / "holdout_idx.npy",
                            SPLITS / "holdout_proba_optimized.parquet", DL_FILE]})
    (RUN / "run.json").write_text(json.dumps(info, indent=2))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
