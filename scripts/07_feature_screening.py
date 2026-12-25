"""Stage 3a: feature-subset screening with stratified 5-fold CV on the DEVELOPMENT set only.
The holdout (20%) is split off first and never touched here. Screening model: LightGBM (paper params) + SMOTE in-fold.
Candidates: baseline-9, Boruta-10, permutation-guided top-k, SHAP-guided top-k (rankings recomputed inside every
training fold), leave-one-out removal (9) and all two-feature removals (36). Resumable (checkpoint CSV)."""
import itertools, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PAPER_SELECTED_9, PROCESSED_DIR, RESULTS_DIR, RANDOM_STATE, TARGET, MODELS_DIR
from src.cv import build_folds, eval_subset, fold_importances, split_dev_holdout

OUT = RESULTS_DIR / "feature_optimization"; OUT.mkdir(parents=True, exist_ok=True)
df = pd.read_parquet(PROCESSED_DIR / __import__("os").environ.get("CHURN_SAMPLE_FILE", "cleaned_sample_200000.parquet"))
X, y = df.drop(columns=TARGET), df[TARGET]
dev, hold = split_dev_holdout(y)
np.save(OUT / "holdout_idx.npy", hold); np.save(OUT / "dev_idx.npy", dev)
Xd, yd = X.iloc[dev].reset_index(drop=True), y.iloc[dev].reset_index(drop=True)
print(f"dev {len(dev):,} holdout {len(hold):,} (holdout untouched)", flush=True)
folds = build_folds(Xd, yd, cache=OUT / "folds.joblib")

imp_path = OUT / "importance_by_fold.csv"
if imp_path.exists():
    imp = pd.read_csv(imp_path)
else:
    imp = pd.concat([fold_importances(f) for f in folds]); imp.to_csv(imp_path, index=False)
print("importances done", flush=True)
rank = {(r.fold, "perm"): None for r in imp.itertuples()}

def top_k(fold_id, method, k):
    d = imp[imp.fold == fold_id].sort_values(f"{method}_rank")
    return list(d.feature.iloc[:k])

cands = {"baseline_9": lambda f: PAPER_SELECTED_9, "boruta_10": lambda f: f["features"]}
for k in range(8, 0, -1):
    cands[f"perm_top{k}"] = (lambda k: lambda f: top_k(f["fold"], "perm", k))(k)
    cands[f"shap_top{k}"] = (lambda k: lambda f: top_k(f["fold"], "shap", k))(k)
for ft in PAPER_SELECTED_9:
    cands[f"drop1_{ft}"] = (lambda ft: lambda f: [c for c in PAPER_SELECTED_9 if c != ft])(ft)
for a, b in itertools.combinations(PAPER_SELECTED_9, 2):
    cands[f"drop2_{a}+{b}"] = (lambda a, b: lambda f: [c for c in PAPER_SELECTED_9 if c not in (a, b)])(a, b)

ck = OUT / "cv_screening.csv"
done = pd.read_csv(ck) if ck.exists() else pd.DataFrame()
seen = set(zip(done.candidate, done.fold)) if len(done) else set()
t0 = time.time(); n = 0
for name, fn in cands.items():
    for f in folds:
        if (name, f["fold"]) in seen: continue
        feats = fn(f)
        m, _ = eval_subset(f, feats)
        row = dict(candidate=name, fold=f["fold"], features=json.dumps(list(feats)), model="lightgbm", smote=True, scaling="sequential", **m)
        pd.DataFrame([row]).to_csv(ck, mode="a", header=not ck.exists(), index=False); n += 1
    print(f"{name} done ({n} evals, {time.time()-t0:.0f}s)", flush=True)
print("SCREENING COMPLETE", flush=True)
