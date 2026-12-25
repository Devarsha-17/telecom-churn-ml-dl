"""Central configuration: paths, paper constants and reference values.

PAPER_REFERENCE values are copied from Asif, Arif & Mukheimer (2025), Results in
Engineering 26, 104629. They are REFERENCE ONLY: they are shown next to our own
measured results for comparison and must never be reported as our achieved results.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = Path(os.environ.get("CHURN_RAW_CSV", ROOT / "data" / "raw" / "Train.csv"))
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
EDA_DIR = RESULTS_DIR / "eda"
MODELS_DIR = ROOT / "models"

RANDOM_STATE = 42
TARGET = "churn"
ID_COL = "user_id"

# Section 3.2.1 of the paper: columns removed during cleaning (lower-case names).
PAPER_DROP_COLUMNS = ["zone1", "zone2", "mrg", "user_id", "region", "top_pack", "freq_top_pack"]

# Section 3.4 / Table 2: the nine features selected by Boruta-RF in the paper.
PAPER_SELECTED_9 = [
    "montant", "frequence_rech", "revenue", "arpu_segment", "frequence",
    "data_volume", "on_net", "regularity", "off_net",
]

# Explicit, data-independent ordering of TENURE (the letter prefix encodes the rank).
TENURE_ORDER = [
    "D 3-6 month", "E 6-9 month", "F 9-12 month", "G 12-15 month",
    "H 15-18 month", "I 18-21 month", "J 21-24 month", "K > 24 month",
]

# Dtypes used when reading the raw CSV (original upper-case column names).
RAW_DTYPES = {
    "user_id": "string", "REGION": "category", "TENURE": "category",
    "MRG": "category", "TOP_PACK": "category",
}

# ---------------------------------------------------------------- paper reference
PAPER_REFERENCE = {
    "n_rows": 2_154_048,
    "n_variables": 17,
    "n_features_after_cleaning": 11,
    "n_features_after_feature_engineering": 10,
    "n_features_after_boruta": 9,
    "churn_total": {"no_churn": 1_750_062, "churn": 403_986},
    "train_rows": 1_292_428, "test_rows": 861_620,
    "train_churn": {"no_churn": 1_050_037, "churn": 242_391},
    "test_churn": {"no_churn": 700_025, "churn": 161_595},
    "zone_missing_over_pct": 90,
    "top_pack_n_categories": 140,
    "boruta": dict(n_estimators=100, perc=90, alpha=0.05, max_iter=100, random_state=42),
    "ensemble_weights": {"xgboost": 2, "catboost": 1, "lightgbm": 3},
    "smote": dict(sampling_strategy=0.5, k_neighbors=5, random_state=42),
    "imputer": dict(estimator="BayesianRidge", initial_strategy="median", max_iter=20, tol=1e-5),
    "metrics_test_60_40": {  # Section 4 / Table 9 (reference only)
        "accuracy": 0.9644, "precision": 0.9282, "recall": 0.8782, "f1": 0.9025,
        "roc_auc": 0.9828, "pr_auc": 0.9601,
    },
    "confusion_matrix": {"tn": 689_043, "fp": 10_982, "fn": 19_687, "tp": 141_908},
    # Table 3: statistics of the selected features AFTER imputation (mean, std, min, max)
    "table3": {
        "montant": (4483.09, 5926.81, 0, 470000),
        "frequence_rech": (8.87, 11.34, 0, 133),
        "revenue": (4664.51, 5970.97, 1, 532177),
        "arpu_segment": (1554.84, 1990.32, 0, 177392),
        "frequence": (10.99, 12.73, 0, 91),
        "data_volume": (2614.38, 9767.18, 0, 1823866),
        "on_net": (186.90, 707.41, 0, 50899),
        "regularity": (28.04, 22.29, 1, 62),
        "off_net": (87.58, 181.74, 0, 22161),
    },
}
