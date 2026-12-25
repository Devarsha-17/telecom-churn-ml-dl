"""Stage 2a: leakage-safe Boruta-RF reproduction.
Stratified 60:40 split (seed 42) -> fit preprocessing on TRAIN only -> Boruta on TRAIN only.
Paper settings: RandomForest n_estimators=100, perc=90, alpha=0.05, max_iter=100, random_state=42.
Usage: python scripts/03_boruta.py --file cleaned_sample_200000.parquet   (or --full)"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from boruta import BorutaPy
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PAPER_REFERENCE as REF, PAPER_SELECTED_9, PROCESSED_DIR, RANDOM_STATE, RESULTS_DIR, TARGET
from src.preprocessing import ChurnPreprocessor

ap = argparse.ArgumentParser()
ap.add_argument("--file", default=__import__("os").environ.get("CHURN_SAMPLE_FILE", "cleaned_sample_200000.parquet")); ap.add_argument("--full", action="store_true")
ap.add_argument("--rf-max-depth", type=int, default=7)
a = ap.parse_args()
name = "cleaned_full.parquet" if a.full else a.file
df = pd.read_parquet(PROCESSED_DIR / name)
X, y = df.drop(columns=TARGET), df[TARGET]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.4, stratify=y, random_state=RANDOM_STATE)
print(f"{name}: train {len(Xtr):,} test {len(Xte):,} (test untouched)", flush=True)

t = time.time(); pre = ChurnPreprocessor().fit(Xtr); Ztr = pre.transform(Xtr)
print(f"preprocessing fit {time.time()-t:.0f}s, imputer iterations={pre.n_iter_}", flush=True)

cfg = REF["boruta"]
rf = RandomForestClassifier(n_jobs=1, max_depth=a.rf_max_depth, random_state=cfg["random_state"])
bor = BorutaPy(rf, n_estimators=cfg["n_estimators"], perc=cfg["perc"], alpha=cfg["alpha"],
               max_iter=cfg["max_iter"], random_state=cfg["random_state"], verbose=1)
t = time.time(); bor.fit(Ztr.to_numpy(), ytr.to_numpy()); secs = time.time() - t

feats = list(Ztr.columns)
res = pd.DataFrame({"feature": feats, "ranking": bor.ranking_,
                    "decision": np.where(bor.support_, "confirmed", np.where(bor.support_weak_, "tentative", "rejected")),
                    "selected": bor.support_, "in_paper_nine": [f in PAPER_SELECTED_9 for f in feats]}).sort_values("ranking")
out = RESULTS_DIR / "reproduction"; out.mkdir(parents=True, exist_ok=True)
tag = "full" if a.full else "sample"
res.to_csv(out / f"boruta_results_{tag}.csv", index=False)
sel = sorted(res.loc[res.selected, "feature"])
meta = dict(data_file=name, is_sample=not a.full, n_train=len(Xtr), n_test_untouched=len(Xte),
            boruta_settings=cfg, rf_max_depth=a.rf_max_depth, rf_max_depth_note="not stated in paper; assumption for tractability",
            features_input=feats, selected=sel, tentative=sorted(res.loc[res.decision == "tentative", "feature"]),
            rejected=sorted(res.loc[res.decision == "rejected", "feature"]), paper_nine=sorted(PAPER_SELECTED_9),
            same_as_paper=sel == sorted(PAPER_SELECTED_9), missing_vs_paper=sorted(set(PAPER_SELECTED_9) - set(sel)),
            extra_vs_paper=sorted(set(sel) - set(PAPER_SELECTED_9)), n_iterations_run=int(getattr(bor, "n_features_", 0) and 0) or None,
            boruta_seconds=round(secs, 1), preprocessing_seconds=pre.fit_seconds_, imputer_iterations=pre.n_iter_,
            note="Selection fitted on the training partition only (paper selected before splitting).")
(out / f"boruta_meta_{tag}.json").write_text(json.dumps(meta, indent=2, default=str))
print(res.to_string(index=False)); print("same as paper:", meta["same_as_paper"], "| missing:", meta["missing_vs_paper"], "| extra:", meta["extra_vs_paper"])
