"""Stage 1: load the raw CSV, clean it, profile it, and save artifacts for the dashboard.
Usage: python scripts/01_profile_dataset.py [--sample 200000]
The raw CSV is only read, never written."""
import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import EDA_DIR, PROCESSED_DIR, RANDOM_STATE
from src.data_cleaning import sample_stratified
from src.data_loader import file_fingerprint, load_raw
from src.profiling import build_profile


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sample", type=int, default=200_000)
    a = ap.parse_args()
    EDA_DIR.mkdir(parents=True, exist_ok=True); PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    t = time.time()
    fp = file_fingerprint(); print("fingerprint", fp, f"({time.time()-t:.1f}s)")
    raw = load_raw(); print("loaded", raw.shape)
    profile, tables, cleaned = build_profile(raw, fp)
    for name, df in tables.items():
        df.to_csv(EDA_DIR / f"{name}.csv", index=False)
    (EDA_DIR / "profile.json").write_text(json.dumps(profile, indent=2, default=str))
    cleaned.to_parquet(PROCESSED_DIR / "cleaned_full.parquet", index=False)
    s = sample_stratified(cleaned, a.sample, RANDOM_STATE)
    s.to_parquet(PROCESSED_DIR / f"cleaned_sample_{a.sample}.parquet", index=False)
    print(f"saved cleaned_full ({len(cleaned):,} rows) and stratified sample ({len(s):,} rows, churn rate {s.churn.mean():.4f})")
    print(f"done in {time.time()-t:.1f}s")


if __name__ == "__main__":
    main()
