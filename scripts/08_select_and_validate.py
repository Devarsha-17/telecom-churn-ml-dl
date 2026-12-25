"""Stage 3b: selection rule -> full-ensemble 5-fold confirmation -> ablations -> holdout -> 60:40 re-run.

SELECTION RULE (fixed before looking at results; uses CV validation folds of the DEV set only):
  A subset is acceptable if its mean PAIRED difference to the 9-feature baseline over the same 5 folds satisfies
      d(PR-AUC) >= -MARGIN_PR   and   d(F1) >= -MARGIN_F1        (MARGIN_PR=0.002, MARGIN_F1=0.005)
  Among acceptable subsets choose the one with the fewest features; ties -> higher mean PR-AUC.
  Fewer features are never assumed to be better: a subset that is not acceptable is rejected.
The holdout is evaluated exactly once, at the end, for the final configuration."""
import json, sys, time
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import MODELS_DIR, PAPER_SELECTED_9, PROCESSED_DIR, RANDOM_STATE, RESULTS_DIR, TARGET
from src.cv import eval_subset
from src.models import MODEL_NAMES, classification_metrics, fit_models, predict_all
from src.preprocessing import ChurnPreprocessor

MARGIN_PR, MARGIN_F1 = 0.002, 0.005
OUT = RESULTS_DIR / "feature_optimization"
METS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
sc = pd.read_csv(OUT / "cv_screening.csv")
sc["feats"] = sc.features.map(json.loads)

# ---- 1. aggregate + paired comparison --------------------------------------------------------------------
agg = sc.groupby("candidate").agg(n_features=("n_features", "first"), **{f"{m}_mean": (m, "mean") for m in METS},
                                  **{f"{m}_std": (m, "std") for m in METS},
                                  train_seconds_mean=("train_seconds", "mean"), predict_seconds_mean=("predict_seconds", "mean")).reset_index()
base = sc[sc.candidate == "baseline_9"].set_index("fold")
for m in ("pr_auc", "f1", "roc_auc"):
    d = sc.assign(d=lambda x: x[m].values - base.loc[x.fold, m].values).groupby("candidate").d
    agg[f"d_{m}_mean"] = agg.candidate.map(d.mean()); agg[f"d_{m}_se"] = agg.candidate.map(d.std() / np.sqrt(5))
agg["wins_vs_baseline_pr_auc"] = agg.candidate.map(sc.assign(w=lambda x: x.pr_auc.values > base.loc[x.fold, "pr_auc"].values).groupby("candidate").w.sum())
agg["family"] = agg.candidate.str.extract(r"^(baseline|boruta|perm|shap|drop1|drop2)")[0]

def pick(margin_pr, margin_f1, pool=None):
    a = agg if pool is None else agg[agg.candidate.isin(pool)]
    ok = a[(a.d_pr_auc_mean >= -margin_pr) & (a.d_f1_mean >= -margin_f1)]
    return ok.sort_values(["n_features", "pr_auc_mean"], ascending=[True, False]).iloc[0]

agg["acceptable"] = (agg.d_pr_auc_mean >= -MARGIN_PR) & (agg.d_f1_mean >= -MARGIN_F1)
agg.sort_values(["n_features", "pr_auc_mean"], ascending=[True, False]).to_csv(OUT / "screening_summary.csv", index=False)
sens = pd.DataFrame([dict(margin_pr=a, margin_f1=b, selected=pick(a, b).candidate, n_features=int(pick(a, b).n_features),
                          pr_auc=round(pick(a, b).pr_auc_mean, 4)) for a, b in [(0, 0), (0.001, 0.0025), (0.002, 0.005), (0.005, 0.01), (0.01, 0.02)]])
sens.to_csv(OUT / "selection_sensitivity.csv", index=False)
winner = pick(MARGIN_PR, MARGIN_F1); print("WINNER", winner.candidate, int(winner.n_features), flush=True)

# representatives per method (smallest acceptable, else best PR-AUC) for the confirmation stage
def rep(fam):
    a = agg[agg.family == fam]; ok = a[a.acceptable]
    return (ok.sort_values(["n_features", "pr_auc_mean"], ascending=[True, False]) if len(ok) else a.sort_values("pr_auc_mean", ascending=False)).iloc[0].candidate
finalists = {"baseline_9": "baseline_9", "boruta_10": "boruta_10", "permutation_guided": rep("perm"), "shap_guided": rep("shap"),
             "removal_guided": rep("drop1") if False else pick(MARGIN_PR, MARGIN_F1, agg[agg.family.isin(["drop1", "drop2"])].candidate).candidate,
             "optimized": winner.candidate}

# ---- final consensus feature set -------------------------------------------------------------------------
imp = pd.read_csv(OUT / "importance_by_fold.csv")
cons = imp.groupby("feature").agg(perm_rank_mean=("perm_rank", "mean"), shap_rank_mean=("shap_rank", "mean"),
                                  perm_importance=("perm_importance", "mean"), shap_mean_abs=("shap_mean_abs", "mean")).reset_index()
cons.to_csv(OUT / "importance_consensus.csv", index=False)
w = winner.candidate
if w.startswith(("perm_top", "shap_top")):
    meth, k = ("perm", int(w.split("top")[1])) if w.startswith("perm") else ("shap", int(w.split("top")[1]))
    final = list(cons.sort_values(f"{meth}_rank_mean").feature.iloc[:k])
    # keep paper column order for readability
    final = [f for f in PAPER_SELECTED_9 if f in final]
else:
    final = sc[sc.candidate == w].feats.iloc[0]
removed = [f for f in PAPER_SELECTED_9 if f not in final]
(OUT / "selected_features.json").write_text(json.dumps(dict(
    optimized_candidate=w, optimized_features=final, removed_vs_paper_nine=removed, baseline_features=PAPER_SELECTED_9,
    rule=dict(margin_pr_auc=MARGIN_PR, margin_f1=MARGIN_F1, description=__doc__.split("SELECTION RULE")[1].split('"""')[0].strip()),
    finalists=finalists, consensus_note="Ranking-based winners use the mean rank over the 5 training-fold rankings"), indent=2))
print("final features:", final, "removed:", removed, flush=True)

# ---- 2. full-ensemble 5-fold confirmation + ablations -----------------------------------------------------
folds = joblib.load(OUT / "folds.joblib")
def fold_feats(cand, fold):  # per-fold features recorded during screening (nested for ranking-based candidates)
    return sc[(sc.candidate == cand) & (sc.fold == fold)].feats.iloc[0]
rows = []
def run(label, cand, scaling="sequential", smote=True, feats_override=None):
    for f in folds:
        feats = feats_override or fold_feats(cand, f["fold"])
        m, _ = eval_subset(f, feats, names=MODEL_NAMES, use_smote=smote, scaling=scaling)
        rows.append(dict(config=label, candidate=cand, scaling=scaling, smote=smote, fold=f["fold"], **m))
    print("ensemble CV", label, scaling, smote, flush=True)
for lab, cand in finalists.items():
    run(lab, cand)
for lab in ("baseline_9", "optimized"):
    cand = finalists[lab]
    run(lab + " | standard scaling", cand, scaling="standard")
    run(lab + " | no SMOTE", cand, smote=False)
cv = pd.DataFrame(rows); cv.to_csv(OUT / "ensemble_cv_folds.csv", index=False)
summ = cv.groupby("config").agg(n_features=("n_features", "first"), **{f"{m}_mean": (m, "mean") for m in METS},
                                **{f"{m}_std": (m, "std") for m in METS}, train_seconds_mean=("train_seconds", "mean"),
                                predict_seconds_mean=("predict_seconds", "mean")).reset_index()
summ.to_csv(OUT / "ensemble_cv_summary.csv", index=False)

# ---- 3. untouched holdout, evaluated once ----------------------------------------------------------------
df = pd.read_parquet(PROCESSED_DIR / __import__("os").environ.get("CHURN_SAMPLE_FILE", "cleaned_sample_200000.parquet"))
X, y = df.drop(columns=TARGET), df[TARGET]
dev, hold = np.load(OUT / "dev_idx.npy"), np.load(OUT / "holdout_idx.npy")
pre = ChurnPreprocessor().fit(X.iloc[dev]); Zd, Zh = pre.transform(X.iloc[dev]), pre.transform(X.iloc[hold])
yd, yh = y.iloc[dev].to_numpy(), y.iloc[hold].to_numpy()
hrows, store = [], {}
for lab, feats in {"baseline_9": PAPER_SELECTED_9, "boruta_10": list(Zd.columns), "optimized": final}.items():
    models, tsec, info = fit_models(Zd[feats].to_numpy(), yd)
    t = time.time(); probas, psec = predict_all(models, Zh[feats].to_numpy())
    hrows.append(dict(config=lab, n_features=len(feats), features=json.dumps(feats), **classification_metrics(yh, probas["ensemble"]),
                      train_seconds=round(sum(tsec.values()), 2), predict_seconds=round(sum(psec.values()), 3)))
    store[lab] = (models, feats)
    pd.DataFrame({"y_true": yh, **probas}).to_parquet(OUT / f"holdout_proba_{lab}.parquet", index=False)
pd.DataFrame(hrows).to_csv(OUT / "holdout_metrics.csv", index=False)
fm = MODELS_DIR / "final"; fm.mkdir(parents=True, exist_ok=True)
joblib.dump(pre, fm / "preprocessor.joblib"); joblib.dump(store["optimized"][0], fm / "models_optimized.joblib")
joblib.dump(store["baseline_9"][0], fm / "models_baseline.joblib")
(fm / "config.json").write_text(json.dumps(dict(optimized_features=final, baseline_features=PAPER_SELECTED_9, preprocessor_input=list(X.columns),
    scope="200k stratified sample (development set), see results", ensemble_weights={"xgboost": 2, "catboost": 1, "lightgbm": 3}), indent=2))
print("holdout done", flush=True)

# ---- 4. same paper methodology (60:40 split, Table 7 params) with optimized vs paper features -------------
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.4, stratify=y, random_state=RANDOM_STATE)
p6 = ChurnPreprocessor().fit(Xtr); Z6, Z6e = p6.transform(Xtr), p6.transform(Xte)
r = []
for lab, feats in {"paper_nine": PAPER_SELECTED_9, "optimized": final}.items():
    models, tsec, info = fit_models(Z6[feats].to_numpy(), ytr.to_numpy())
    probas, psec = predict_all(models, Z6e[feats].to_numpy())
    r.append(dict(config=lab, n_features=len(feats), **classification_metrics(yte, probas["ensemble"]),
                  train_seconds=round(sum(tsec.values()), 2), predict_seconds=round(sum(psec.values()), 3)))
pd.DataFrame(r).to_csv(OUT / "rerun_60_40_optimized_vs_paper.csv", index=False)
print("RERUN COMPLETE", flush=True)
