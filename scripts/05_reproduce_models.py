"""Stage 2b: paper-style 60:40 reproduction with the paper's nine features (baseline).
Preprocessing and SMOTE are fitted on the training partition only; the test partition is used once for evaluation.
Usage: python scripts/05_reproduce_models.py [--tune] [--file cleaned_sample_200000.parquet | --full]"""
import argparse, json, sys, time
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.model_selection import train_test_split
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import MODELS_DIR, PAPER_REFERENCE as REF, PAPER_SELECTED_9, PROCESSED_DIR, RANDOM_STATE, RESULTS_DIR, TARGET
from src.models import (ENSEMBLE_WEIGHTS, MODEL_NAMES, classification_metrics, fit_models, predict_all, tune_model, apply_smote)
from src.preprocessing import ChurnPreprocessor

ap = argparse.ArgumentParser()
ap.add_argument("--file", default=__import__("os").environ.get("CHURN_SAMPLE_FILE", "cleaned_sample_200000.parquet")); ap.add_argument("--full", action="store_true")
ap.add_argument("--tune", action="store_true"); ap.add_argument("--n-iter", type=int, default=6)
a = ap.parse_args()
name = "cleaned_full.parquet" if a.full else a.file
scope = "full" if a.full else "sample"; mode = "tuned" if a.tune else "paper_params"
out = RESULTS_DIR / "reproduction" / "models"; out.mkdir(parents=True, exist_ok=True)
df = pd.read_parquet(PROCESSED_DIR / name)
X, y = df.drop(columns=TARGET), df[TARGET]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.4, stratify=y, random_state=RANDOM_STATE)
t = time.time(); pre = ChurnPreprocessor().fit(Xtr)
Ztr, Zte = pre.transform(Xtr)[PAPER_SELECTED_9], pre.transform(Xte)[PAPER_SELECTED_9]
prep_s = round(time.time() - t, 1); print(f"{name}: train {len(Ztr):,} test {len(Zte):,}; preprocessing {prep_s}s", flush=True)

params, tune_meta = None, {}
if a.tune:
    params = {}
    Xs, ys = Ztr.to_numpy(), ytr.to_numpy()
    for m in MODEL_NAMES:
        params[m], tune_meta[m] = tune_model(m, Xs, ys, n_iter=a.n_iter); print("tuned", m, params[m], tune_meta[m], flush=True)
models, train_s, smote_info = fit_models(Ztr.to_numpy(), ytr.to_numpy(), params)
probas, pred_s = predict_all(models, Zte.to_numpy())
rows = []
for k in MODEL_NAMES + ["ensemble"]:
    rows.append(dict(model=k, **classification_metrics(yte, probas[k]), train_seconds=train_s.get(k, sum(train_s.values())),
                     predict_seconds=pred_s[k], n_features=len(PAPER_SELECTED_9), n_train=smote_info["n_after_smote"],
                     scope=scope, hyperparameters=mode))
res = pd.DataFrame(rows); res.to_csv(out / f"metrics_{scope}_{mode}.csv", index=False)

curves = []
for k, p in probas.items():
    fpr, tpr, _ = roc_curve(yte, p); pr, rc, _ = precision_recall_curve(yte, p)
    i = np.linspace(0, len(fpr) - 1, min(600, len(fpr))).astype(int); j = np.linspace(0, len(pr) - 1, min(600, len(pr))).astype(int)
    curves.append(pd.DataFrame({"model": k, "curve": "roc", "x": fpr[i], "y": tpr[i]}))
    curves.append(pd.DataFrame({"model": k, "curve": "pr", "x": rc[j], "y": pr[j]}))
pd.concat(curves).to_csv(out / f"curves_{scope}_{mode}.csv", index=False)
pd.DataFrame({"y_true": yte.values, **{k: v for k, v in probas.items()}}).to_parquet(out / f"test_proba_{scope}_{mode}.parquet", index=False)
md = MODELS_DIR / f"reproduction_{scope}_{mode}"; md.mkdir(parents=True, exist_ok=True)
joblib.dump(pre, md / "preprocessor.joblib"); joblib.dump(models, md / "models.joblib")
(md / "features.json").write_text(json.dumps(PAPER_SELECTED_9))
(out / f"meta_{scope}_{mode}.json").write_text(json.dumps(dict(
    data_file=name, is_sample=not a.full, n_train=len(Ztr), n_test=len(Zte), smote=smote_info, features=PAPER_SELECTED_9,
    ensemble_weights=ENSEMBLE_WEIGHTS, hyperparameters_mode=mode, params_used=params or "paper Table 7", tuning=tune_meta,
    preprocessing_seconds=prep_s, test_churn_rate=float(yte.mean()), paper_reference_metrics=REF["metrics_test_60_40"],
    note="Paper reference metrics are shown for comparison only."), indent=2, default=str))
pd.set_option("display.width", 200)
print(res[["model", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "train_seconds"]].round(4).to_string(index=False))
