"""Stage 4a: precompute global SHAP values (holdout rows) and example customers for the final pipelines."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PROCESSED_DIR, RESULTS_DIR, TARGET
from src.explain import FinalPipeline, RAW_COLUMNS

OUT = RESULTS_DIR / "explain"; OUT.mkdir(parents=True, exist_ok=True)
FO = RESULTS_DIR / "feature_optimization"
df = pd.read_parquet(PROCESSED_DIR / __import__("os").environ.get("CHURN_SAMPLE_FILE", "cleaned_sample_200000.parquet"))
dev, hold = np.load(FO / "dev_idx.npy"), np.load(FO / "holdout_idx.npy")
X, y = df.drop(columns=TARGET), df[TARGET]

p0 = FinalPipeline("optimized")
bg = p0.pre.transform_unscaled(X.iloc[dev]).sample(5000, random_state=42).reset_index(drop=True)
bg.to_parquet(OUT / "background_unscaled.parquet", index=False)
Xh, yh = X.iloc[hold], y.iloc[hold].to_numpy()
rng = np.random.RandomState(42); sub = np.sort(rng.choice(len(Xh), 3000, replace=False))
for which in ("optimized", "baseline"):
    p = FinalPipeline(which)
    Z, U = p.scaled(Xh.iloc[sub]), p.units(Xh.iloc[sub])
    sv, base = p.shap_values(Z.to_numpy())
    proba = p.proba_from_scaled(Z.to_numpy())["ensemble"]
    out = pd.DataFrame({"y_true": yh[sub], "proba": proba, "base_value": base})
    for j, f in enumerate(p.features):
        out[f"{f}__shap"] = sv[:, j]; out[f"{f}__value"] = U[f].to_numpy()
    out.to_parquet(OUT / f"shap_holdout_{which}.parquet", index=False)
    pd.DataFrame({"feature": p.features, "mean_abs_shap": np.abs(sv).mean(0)}).sort_values("mean_abs_shap", ascending=False)\
        .to_csv(OUT / f"shap_importance_{which}.csv", index=False)
    print(which, "SHAP rows", len(out), "mean|SHAP|", dict(zip(p.features, np.abs(sv).mean(0).round(3))), flush=True)

# example customers from the whole holdout (optimized pipeline): most confident TP / TN / FP / FN
proba_all = p0.predict(Xh)["ensemble"]; pred = (proba_all >= 0.5).astype(int)
ex = {}
for name, mask, asc in (("true_positive", (pred == 1) & (yh == 1), False), ("true_negative", (pred == 0) & (yh == 0), True),
                        ("false_positive", (pred == 1) & (yh == 0), False), ("false_negative", (pred == 0) & (yh == 1), True)):
    idx = np.where(mask)[0]; i = idx[np.argsort(proba_all[idx])[0 if asc else -1]]
    ex[name] = dict(row={c: (None if pd.isna(Xh.iloc[i][c]) else float(Xh.iloc[i][c])) for c in RAW_COLUMNS},
                    actual=int(yh[i]), predicted_proba=float(proba_all[i]))
(OUT / "examples.json").write_text(json.dumps(ex, indent=2)); print({k: round(v["predicted_proba"], 3) for k, v in ex.items()})
# LIME smoke test on one example
p0 = FinalPipeline("optimized")  # reload now that the background file exists
row = p0.make_raw(ex["true_positive"]["row"]); l, pr = p0.lime(p0.units(row).to_numpy()[0], num_samples=500)
print(l.to_string(index=False), "proba", round(pr, 3))
