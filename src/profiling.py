"""Dataset profiling. All numbers are computed from the real CSV; nothing is hard-coded
except the paper's REFERENCE values (src.config.PAPER_REFERENCE), which are used only
to build comparison tables with an explicit match / differs / pending status."""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import PAPER_DROP_COLUMNS, PAPER_REFERENCE as REF, PAPER_SELECTED_9, RANDOM_STATE, TARGET
from .data_cleaning import OFFNET_RULES, apply_off_net, clean_dataset, compute_off_net, standardize_columns

USAGE_COLS = ["montant", "frequence_rech", "revenue", "arpu_segment", "frequence",
              "data_volume", "on_net", "orange", "tigo"]


def column_table(raw: pd.DataFrame) -> pd.DataFrame:
    n = len(raw)
    rows = []
    for c in raw.columns:
        s = raw[c]
        rows.append({
            "column": c, "dtype": str(s.dtype), "non_null": int(s.notna().sum()),
            "missing": int(s.isna().sum()), "missing_pct": round(s.isna().mean() * 100, 2),
            "n_unique": int(s.nunique(dropna=True)),
            "role": "target" if c == "CHURN" else ("identifier" if c == "user_id" else "predictor"),
            "paper_action": "dropped" if c.lower() in PAPER_DROP_COLUMNS else
                            ("target" if c == "CHURN" else "kept"),
        })
    return pd.DataFrame(rows)


def duplicate_report(raw: pd.DataFrame, cleaned: pd.DataFrame) -> dict:
    no_id = raw.drop(columns=["user_id"])
    feats = [c for c in cleaned.columns if c != TARGET]
    usage_all_na = cleaned[[c for c in USAGE_COLS]].isna().all(axis=1)
    dup_mask = cleaned.duplicated(keep=False)
    grp = cleaned[dup_mask].groupby(list(cleaned.columns[:-1]), dropna=False, observed=True)[TARGET].nunique()
    return {
        "exact_duplicate_rows_all_columns": int(raw.duplicated().sum()),
        "duplicate_user_ids": int(raw["user_id"].duplicated().sum()),
        "duplicate_rows_excluding_user_id": int(no_id.duplicated().sum()),
        "duplicate_rows_after_paper_cleaning_extra_copies": int(cleaned.duplicated().sum()),
        "rows_in_duplicate_groups_after_cleaning": int(dup_mask.sum()),
        "duplicate_groups_after_cleaning": int(len(grp)),
        "duplicate_groups_with_conflicting_labels": int((grp > 1).sum()),
        "duplicate_rows_that_are_all_usage_missing": int((dup_mask & usage_all_na).sum()),
        "note": ("No exact duplicates exist because user_id is unique. After removing the identifier, "
                 "many rows share identical (mostly all-missing) feature vectors. The paper does not "
                 "deduplicate (it keeps 2,154,048 rows), so neither do we; this is reported for transparency."),
    }


def missing_pattern(cleaned: pd.DataFrame) -> pd.DataFrame:
    k = cleaned[USAGE_COLS].isna().sum(axis=1).rename("n_usage_cols_missing")
    g = cleaned.groupby(k, observed=True)[TARGET].agg(rows="size", churn_rate="mean").reset_index()
    g["pct_of_rows"] = (g["rows"] / len(cleaned) * 100).round(2)
    g["churn_rate"] = g["churn_rate"].round(4)
    return g


def tenure_table(cleaned: pd.DataFrame) -> pd.DataFrame:
    from .config import TENURE_ORDER
    g = cleaned.groupby("tenure", observed=True)[TARGET].agg(rows="size", churn_rate="mean").reset_index()
    g["tenure_label"] = g["tenure"].astype(int).map(dict(enumerate(TENURE_ORDER)))
    g["churn_rate"] = g["churn_rate"].round(4)
    return g[["tenure", "tenure_label", "rows", "churn_rate"]]


def offnet_rule_comparison(cleaned: pd.DataFrame) -> pd.DataFrame:
    """Raw-space statistics of off_net under each missing-value rule (before imputation)."""
    o, t = cleaned["orange"], cleaned["tigo"]
    rows = []
    for rule, desc in OFFNET_RULES.items():
        s = compute_off_net(o, t, "sum_min_count1" if rule == "impute_then_sum" else rule)
        label = rule + (" (shown as min_count=1 proxy; true values need imputation)" if rule == "impute_then_sum" else "")
        rows.append({"rule": label, "description": desc, "non_null": int(s.notna().sum()),
                     "missing_pct": round(s.isna().mean() * 100, 2), "mean": round(float(s.mean()), 2),
                     "std": round(float(s.std()), 2), "min": float(s.min()), "max": float(s.max())})
    rows.append({"rule": "paper Table 3 (after imputation)", "description": "reference only",
                 "non_null": REF["n_rows"], "missing_pct": 0.0, "mean": REF["table3"]["off_net"][0],
                 "std": REF["table3"]["off_net"][1], "min": REF["table3"]["off_net"][2],
                 "max": REF["table3"]["off_net"][3]})
    return pd.DataFrame(rows)


def split_check(y: pd.Series) -> dict:
    """Does a stratified 60:40 split with random_state=42 give the paper's class counts?"""
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.4, stratify=y.values, random_state=RANDOM_STATE)
    got = {"train_rows": len(tr), "test_rows": len(te),
           "train_churn": int(y.values[tr].sum()), "test_churn": int(y.values[te].sum())}
    got["matches_paper"] = (got["train_rows"] == REF["train_rows"] and got["test_rows"] == REF["test_rows"]
                            and got["train_churn"] == REF["train_churn"]["churn"]
                            and got["test_churn"] == REF["test_churn"]["churn"])
    return got


def paper_checks(raw, cleaned, report, split) -> pd.DataFrame:
    low = standardize_columns(raw)
    rows = []

    def add(check, paper, actual, status, note=""):
        rows.append({"check": check, "paper": paper, "actual": actual, "status": status, "note": note})

    ok = lambda b: "match" if b else "differs"
    add("Number of records", f"{REF['n_rows']:,}", f"{len(raw):,}", ok(len(raw) == REF["n_rows"]))
    add("Predictor variables (excl. user_id and churn)", REF["n_variables"], raw.shape[1] - 2,
        ok(raw.shape[1] - 2 == REF["n_variables"]), f"CSV has {raw.shape[1]} columns in total")
    ct = raw["CHURN"].value_counts()
    add("Churn / no-churn counts", f"{REF['churn_total']['churn']:,} / {REF['churn_total']['no_churn']:,}",
        f"{ct.get(1, 0):,} / {ct.get(0, 0):,}",
        ok(ct.get(1, 0) == REF["churn_total"]["churn"] and ct.get(0, 0) == REF["churn_total"]["no_churn"]))
    add("All 7 columns the paper removes exist in the CSV", "7", f"{len(report['dropped'])}",
        ok(len(report["dropped"]) == 7), ", ".join(report["not_present"]) or "all present")
    z = [round(low[c].isna().mean() * 100, 1) for c in ("zone1", "zone2")]
    add("zone1 / zone2 missing > 90%", "> 90%", f"{z[0]}% / {z[1]}%", ok(min(z) > 90))
    add("MRG has a single unique value", "1", int(low["mrg"].nunique()), ok(low["mrg"].nunique() == 1),
        f"value = {low['mrg'].dropna().unique().tolist()}")
    add("top_pack cardinality", REF["top_pack_n_categories"], int(low["top_pack"].nunique()),
        ok(low["top_pack"].nunique() == REF["top_pack_n_categories"]))
    add("Features retained after cleaning", REF["n_features_after_cleaning"],
        report["n_features_after_cleaning"], ok(report["n_features_after_cleaning"] == 11),
        ", ".join(report["features_after_cleaning"]))
    after = apply_off_net(cleaned.fillna(0)).shape[1] - 1
    add("Features after off_net = tigo + orange", REF["n_features_after_feature_engineering"], after,
        ok(after == REF["n_features_after_feature_engineering"]))
    add("Features after Boruta-RF", REF["n_features_after_boruta"], "-", "pending",
        "Boruta stage not run yet")
    add("Stratified 60:40 split (seed 42) sizes", f"{REF['train_rows']:,} / {REF['test_rows']:,}",
        f"{split['train_rows']:,} / {split['test_rows']:,}",
        ok(split["train_rows"] == REF["train_rows"] and split["test_rows"] == REF["test_rows"]))
    add("Churn counts in train / test (paper Fig. 3)",
        f"{REF['train_churn']['churn']:,} / {REF['test_churn']['churn']:,}",
        f"{split['train_churn']:,} / {split['test_churn']:,}", ok(split["matches_paper"]),
        "sklearn train_test_split(stratify=y, random_state=42) on row index")

    # Table 3: regularity has no missing values, so mean/std must match the paper directly.
    reg = cleaned["regularity"].astype("float64")
    t3 = REF["table3"]["regularity"]
    add("regularity mean / std vs paper Table 3 (no missing values)", f"{t3[0]} / {t3[1]}",
        f"{reg.mean():.2f} / {reg.std():.2f}", ok(round(reg.mean(), 2) == t3[0] and round(reg.std(), 2) == t3[1]),
        "Strong evidence that the uploaded CSV is the paper's dataset")
    o_net = compute_off_net(cleaned["orange"], cleaned["tigo"], "sum_min_count1")
    for f in PAPER_SELECTED_9:
        s = o_net if f == "off_net" else cleaned[f]
        mx = float(s.max())
        pmx = REF["table3"][f][3]
        note = "Table 3 is post-imputation; the observed raw max should equal it"
        if f == "on_net" and mx != pmx:
            note = "Paper Table 3 lists 50899 but its own Table 6 lists 50809 (SMOTE data); likely a typo in Table 3"
        add(f"max({f}) raw observed vs paper Table 3", pmx, int(mx), ok(mx == pmx), note)
    add("Post-imputation means/stds vs Table 3", "see Table 3", "-", "pending", "Needs the imputation stage")
    return pd.DataFrame(rows)


def build_profile(raw: pd.DataFrame, fingerprint: dict | None = None):
    """Compute every table/figure input. Returns (profile_dict, tables_dict, cleaned_df)."""
    t0 = time.time()
    cleaned, report = clean_dataset(raw)
    n = len(raw)
    ct = raw["CHURN"].value_counts().sort_index()
    split = split_check(cleaned[TARGET])
    dup = duplicate_report(raw, cleaned)

    num_raw = raw.select_dtypes("number").drop(columns=["CHURN"])
    desc = num_raw.describe(percentiles=[.25, .5, .75]).T
    desc.insert(0, "missing_pct", (num_raw.isna().mean() * 100).round(2))
    desc = desc.round(2).reset_index().rename(columns={"index": "feature"})

    corr_df = cleaned.copy()
    corr_df["off_net"] = compute_off_net(cleaned["orange"], cleaned["tigo"], "sum_min_count1")
    corr = corr_df.corr(method="pearson").round(4)  # pairwise-complete

    funnel = pd.DataFrame([
        {"stage": "Raw CSV", "columns": raw.shape[1], "note": "user_id + 17 predictors + CHURN"},
        {"stage": "Remove user_id (identifier)", "columns": raw.shape[1] - 1, "note": "18 columns"},
        {"stage": "Paper drops (zone1, zone2, mrg, region, top_pack, freq_top_pack)",
         "columns": len(cleaned.columns), "note": "11 features + CHURN"},
        {"stage": "off_net = tigo + orange", "columns": len(cleaned.columns) - 1,
         "note": "10 features + CHURN (computed per fold)"},
        {"stage": "Boruta-RF (paper reports 9)", "columns": None, "note": "pending: Boruta stage"},
    ])

    profile = {
        "fingerprint": fingerprint or {}, "n_rows": n, "n_columns": raw.shape[1],
        "columns_original": list(raw.columns),
        "predictors_excl_id": [c for c in raw.columns if c not in ("user_id", "CHURN")],
        "cleaning_report": report, "churn_counts": {"no_churn": int(ct.get(0, 0)), "churn": int(ct.get(1, 0))},
        "churn_rate": float(raw["CHURN"].mean()),
        "duplicates": dup, "split_check": split,
        "all_usage_missing_rows": int(cleaned[USAGE_COLS].isna().all(axis=1).sum()),
        "total_missing_cells_raw": int(raw.isna().sum().sum()),
        "memory_raw_gb": round(raw.memory_usage(deep=True).sum() / 1e9, 3),
        "profile_seconds": None,
    }
    tables = {
        "columns": column_table(raw), "describe_raw": desc, "correlation": corr.reset_index().rename(columns={"index": "feature"}),
        "missing_pattern": missing_pattern(cleaned), "tenure": tenure_table(cleaned),
        "offnet_rules": offnet_rule_comparison(cleaned), "funnel": funnel,
        "paper_checks": paper_checks(raw, cleaned, report, split),
        "preview_head": raw.head(20), "preview_random": raw.sample(20, random_state=RANDOM_STATE),
    }
    profile["profile_seconds"] = round(time.time() - t0, 1)
    return profile, tables, cleaned
