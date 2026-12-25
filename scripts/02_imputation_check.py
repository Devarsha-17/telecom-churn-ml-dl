"""Diagnostic: which off_net rule reproduces the paper's post-imputation Table 3 statistics?
The paper appears to impute the whole dataset, so here (DIAGNOSTIC ONLY, not used for modelling)
the preprocessor is fitted and applied on the same stratified sample.  Usage: --sample parquet"""
import argparse, sys, time
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PAPER_REFERENCE as REF, PAPER_SELECTED_9, PROCESSED_DIR, RESULTS_DIR, TARGET
from src.data_cleaning import OFFNET_RULES
from src.preprocessing import ChurnPreprocessor

ap = argparse.ArgumentParser(); ap.add_argument("--file", default=__import__("os").environ.get("CHURN_SAMPLE_FILE", "cleaned_sample_200000.parquet")); a = ap.parse_args()
df = pd.read_parquet(PROCESSED_DIR / a.file); X = df.drop(columns=TARGET)
rows = []
for rule in OFFNET_RULES:
    t = time.time()
    p = ChurnPreprocessor(offnet_rule=rule, scaling="none").fit(X)
    U = p.transform_unscaled(X); print(rule, f"n_iter={p.n_iter_} {time.time()-t:.0f}s", flush=True)
    for f in PAPER_SELECTED_9:
        pm, ps, pmin, pmax = REF["table3"][f]
        rows.append(dict(rule=rule, feature=f, n_rows=len(U), our_mean=round(U[f].mean(), 2), paper_mean=pm,
                         mean_rel_diff_pct=round((U[f].mean() - pm) / pm * 100, 1) if pm else None,
                         our_std=round(U[f].std(), 2), paper_std=ps, our_min=U[f].min(), paper_min=pmin,
                         our_max=U[f].max(), paper_max=pmax, imputer_iterations=p.n_iter_))
out = pd.DataFrame(rows); out.to_csv(RESULTS_DIR / "reproduction" / "imputation_vs_table3.csv", index=False)
print(out.groupby("rule").mean_rel_diff_pct.apply(lambda s: s.abs().mean()).round(1).rename("mean |rel diff| %"))
