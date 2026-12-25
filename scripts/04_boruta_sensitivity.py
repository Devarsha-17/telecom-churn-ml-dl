"""Is 'tenure confirmed by Boruta' robust? Re-runs Boruta on the same leakage-safe training sample
while varying RF depth, seed and perc (perc=100 is Boruta's stricter original threshold)."""
import sys, time, json
from pathlib import Path
import pandas as pd
from boruta import BorutaPy
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PAPER_SELECTED_9, PROCESSED_DIR, RANDOM_STATE, RESULTS_DIR, TARGET
from src.preprocessing import ChurnPreprocessor

df = pd.read_parquet(PROCESSED_DIR / __import__("os").environ.get("CHURN_SAMPLE_FILE", "cleaned_sample_200000.parquet"))
X, y = df.drop(columns=TARGET), df[TARGET]
Xtr, _, ytr, _ = train_test_split(X, y, test_size=0.4, stratify=y, random_state=RANDOM_STATE)
Z = ChurnPreprocessor().fit_transform(Xtr)
rows = []
for depth, perc, seed in [(5, 90, 42), (7, 100, 42), (7, 90, 7), (None, 90, 42)]:
    t = time.time()
    b = BorutaPy(RandomForestClassifier(n_jobs=1, max_depth=depth, random_state=seed), n_estimators=100,
                 perc=perc, alpha=0.05, max_iter=100, random_state=seed)
    b.fit(Z.to_numpy(), ytr.to_numpy())
    sel = sorted(Z.columns[b.support_]); weak = sorted(Z.columns[b.support_weak_])
    rows.append(dict(rf_max_depth=depth, perc=perc, seed=seed, selected_n=len(sel), tentative=weak,
                     rejected=sorted(set(Z.columns) - set(sel) - set(weak)), tenure_selected="tenure" in sel,
                     matches_paper_nine=sel == sorted(PAPER_SELECTED_9), seconds=round(time.time() - t)))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(RESULTS_DIR / "reproduction" / "boruta_sensitivity_sample.csv", index=False)
