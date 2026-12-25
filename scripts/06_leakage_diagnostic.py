"""DIAGNOSTIC ONLY - never used for model selection or reported as our result.
Tests which plausible paper-style shortcuts could inflate metrics toward the paper's reported ~0.96 accuracy.
 A  imputer fitted on ALL rows INCLUDING the churn column (paper Fig. 2 shows churn in the imputed table)
 B  imputer fitted on ALL rows (train+test) but WITHOUT the target
 C  SMOTE applied to ALL data before the 60:40 split
 S  leakage-safe baseline (our implementation)
Same sample, split, nine features, paper hyper-parameters and 2:1:3 ensemble in every scenario."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PAPER_SELECTED_9, PROCESSED_DIR, RANDOM_STATE, RESULTS_DIR, TARGET
from src.models import apply_smote, classification_metrics, fit_models, predict_all
from src.preprocessing import ChurnPreprocessor

df = pd.read_parquet(PROCESSED_DIR / __import__("os").environ.get("CHURN_SAMPLE_FILE", "cleaned_sample_200000.parquet"))
X, y = df.drop(columns=TARGET), df[TARGET]
itr, ite = train_test_split(np.arange(len(df)), test_size=0.4, stratify=y, random_state=RANDOM_STATE)
rows = []

def evaluate(tag, desc, Ztr, ytr, Zte, yte, smote=True):
    models, _, _ = fit_models(Ztr[PAPER_SELECTED_9].to_numpy(), np.asarray(ytr), use_smote=smote)
    p, _ = predict_all(models, Zte[PAPER_SELECTED_9].to_numpy())
    m = classification_metrics(yte, p["ensemble"]); rows.append(dict(scenario=tag, description=desc, **m)); print(tag, {k: round(v, 4) for k, v in m.items() if k in ("accuracy","precision","recall","f1","roc_auc")}, flush=True)

# S: leakage-safe
pre = ChurnPreprocessor().fit(X.iloc[itr])
evaluate("S", "Leakage-safe (ours): everything fitted on train only", pre.transform(X.iloc[itr]), y.iloc[itr], pre.transform(X.iloc[ite]), y.iloc[ite])

# A: label inside the imputation matrix
XA = X.copy(); XA["churn_in_imputer"] = y.values
pA = ChurnPreprocessor().fit(XA); ZA = pA.transform(XA).drop(columns="churn_in_imputer")
evaluate("A", "Imputer fitted on all rows WITH churn column (target leakage)", ZA.iloc[itr], y.iloc[itr], ZA.iloc[ite], y.iloc[ite])

# B: imputer/scaler fitted on all rows, no target
pB = ChurnPreprocessor().fit(X); ZB = pB.transform(X)
evaluate("B", "Imputer+scalers fitted on train+test rows, no target (mild transductive leakage)", ZB.iloc[itr], y.iloc[itr], ZB.iloc[ite], y.iloc[ite])

# C: SMOTE before split (synthetic points in the test set)
Zs = pB.transform(X)[PAPER_SELECTED_9]
Xr, yr = apply_smote(Zs.to_numpy(), y.to_numpy())
a, b = train_test_split(np.arange(len(yr)), test_size=0.4, stratify=yr, random_state=RANDOM_STATE)
evaluate("C", "SMOTE on all data BEFORE the split (synthetic samples in test)", pd.DataFrame(Xr[a], columns=PAPER_SELECTED_9), yr[a],
         pd.DataFrame(Xr[b], columns=PAPER_SELECTED_9), yr[b], smote=False)
out = pd.DataFrame(rows); out.to_csv(RESULTS_DIR / "reproduction" / "models" / "leakage_diagnostic_sample.csv", index=False)
