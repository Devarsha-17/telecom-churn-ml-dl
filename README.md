# Feature Optimization for Telecom Customer Churn Prediction
**Integrated final-year project:** Start with [PROJECT.md](PROJECT.md) to run the saved models and explore the ML vs DL page. The sections below document the original ML project.

Reproduction, feature selection and validation of an explainable ML pipeline
(base paper: Asif, Arif & Mukheimer 2025, *Results in Engineering* 26, 104629; dataset: Expresso churn, `Train.csv`).

## Status
| Stage | State |
|---|---|
| 1. Data loading, cleaning module, profiling, **Dataset Analysis page** | **Done, tested** |
| 2a. Preprocessing (Bayesian-Ridge imputation, sequential scaling) + Boruta-RF, **Paper Reproduction page (partial)** | **Done on a 200k sample, tested; full-data run pending** |
| 2b. XGB/CatBoost/LGBM, RandomizedSearchCV, SMOTE, 2:1:3 weighted voting, 60:40 reproduction, leakage diagnostic | **Done on a 200k sample, tested** |
| 3. Feature optimization: permutation/SHAP/removal screening, selection rule, 5-fold ensemble CV, holdout, 60:40 re-run, **Feature Optimization page** | **Done on a 200k sample, tested** |
| 4. All nine Streamlit pages (Overview, Dataset, Reproduction, Feature Optimization, Model Training, 5-Fold, Evaluation, Explainable AI, Customer Prediction) | **Done, each page tested headlessly** |
| 5. Full-data (2.15M row) runs | **Not done.** `notebooks/colab_full_experiments.ipynb` is written but never executed |
| 3. Feature optimization (permutation, SHAP, removal experiments) | Not started |
| 4. Stratified 5-fold validation, holdout test, remaining pages | Not started |

Only finished pages appear in the app. No result in the app is hard-coded; paper numbers appear only as labelled references.

## Run
```bash
pip install -r requirements.txt
# put the original file at data/raw/Train.csv  (or: export CHURN_RAW_CSV=/path/to/Train.csv)
python scripts/01_profile_dataset.py        # ~20 s; writes results/eda/* and data/processed/*
python scripts/02_imputation_check.py       # off_net rule vs paper Table 3 (sample diagnostic)
python scripts/03_boruta.py                 # leakage-safe Boruta-RF (add --full for all rows)
python scripts/04_boruta_sensitivity.py     # robustness of the Boruta result
python scripts/05_reproduce_models.py [--tune]   # 60:40 reproduction with the paper's nine features
python scripts/06_leakage_diagnostic.py     # why the paper's ~0.96 is not reproduced
python scripts/09_explain.py                # SHAP values, LIME background and example customers
python -m pytest tests -q                   # 25 tests
streamlit run app.py
```

## Layout
`src/config.py` paths + paper constants (reference only) · `src/data_loader.py` read-only CSV access ·
`src/data_cleaning.py` stateless cleaning · `src/profiling.py` statistics and paper checks ·
`pages/` Streamlit pages · `scripts/` pipeline stages · `results/` saved artifacts · `tests/`.

## Verified facts about the uploaded dataset (computed, see `results/eda/paper_checks.csv`)
- 2,154,048 rows, 19 columns = `user_id` + 17 predictors + `CHURN`; churn 403,986 / no churn 1,750,062.
- Paper's 7 dropped columns all exist -> 11 features (paper: 11) -> 10 after `off_net` (paper: 10) -> Boruta (paper: 9, **pending**).
- A stratified 60:40 split with `random_state=42` reproduces the paper's train/test churn counts exactly (242,391 / 161,595).
- `regularity` mean/std equal the paper's Table 3; maxima of 8 of 9 selected features match.
- **Difference:** paper Table 3 lists `on_net` max = 50,899; the CSV (and the paper's own Table 6) give 50,809.
- 23.8% of rows have all nine usage columns missing and churn at 53.0% (vs 8.1% otherwise): missingness is informative.
- No duplicate `user_id`; after dropping it, 686,050 extra duplicate feature rows exist (not removed, as in the paper);
  3,399 duplicate groups carry conflicting labels.

## Stage 2a findings (200k stratified sample; labelled as sampled in the app)
- **`off_net` rule settled empirically:** `impute_then_sum` gives post-imputation feature means closest to paper Table 3
  (mean abs. diff 0.6% vs 0.9% / 1.0% for the alternatives). The paper's "scaled tolerance 18.24" equals 1e-5 x max(data_volume),
  confirming scikit-learn `tol=1e-5`.
- **Boruta did NOT reproduce the paper's nine features.** All 10 features, including `tenure`, were confirmed (8 iterations);
  the paper reports `tenure` eliminated. Robust across RF depth 5/7, seed 42/7 and perc 90/100 (an unlimited-depth run was too slow
  on 1 CPU and is marked not completed). The nine paper features remain the optimization baseline; the 10-feature set is reported separately.
- Unstated in the paper and therefore assumptions: RF `max_depth=7` inside Boruta, clipping of imputed values to the training range.
- A full-data Boruta run is still required before concluding anything about the paper.

## Stage 2b findings (200k sample, 60:40 stratified, paper's nine features, leakage-safe)
| | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Ours, ensemble, paper Table 7 params | 0.8518 | 0.5868 | 0.7081 | 0.6418 | 0.8968 |
| Ours, ensemble, own RandomizedSearchCV | 0.8516 | 0.5859 | 0.7116 | 0.6427 | 0.8974 |
| Paper (reference only) | 0.9644 | 0.9282 | 0.8782 | 0.9025 | 0.9828 |
- The paper's metrics are **not** reproduced by a leakage-safe pipeline; tuning does not change this.
- Diagnostic (`06_leakage_diagnostic.py`): imputing with the churn column present gives acc 0.966 / F1 0.903 / AUC 0.979,
  very close to the paper; imputing on train+test without the target, or SMOTE before the split, does not. This is consistent
  with target leakage in the paper but is not proof. Diagnostic numbers are never used as results.
- Consequence: all later comparisons (feature optimization, 5-fold CV) use the leakage-safe ~0.85 / ~0.64 level as the baseline.

## Stage 3 findings (200k sample; 80% development set with 5-fold CV, 20% holdout used once)
Full 2:1:3 ensemble, mean over 5 folds:
| Features | n | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Train s |
|---|---|---|---|---|---|---|---|---|
| Paper nine (baseline) | 9 | 0.8535 | 0.5899 | 0.7187 | 0.6479 | 0.8996 | 0.6412 | 12.8 |
| Boruta (incl. tenure) | 10 | 0.8549 | 0.5946 | 0.7123 | 0.6481 | 0.8997 | 0.6415 | 12.9 |
| Optimized: montant, data_volume, regularity | 3 | 0.8491 | 0.5767 | 0.7357 | 0.6465 | 0.8991 | 0.6403 | 10.2 |
- Selection rule (fixed in advance): fewest features whose paired CV drop vs baseline is <= 0.002 PR-AUC and <= 0.005 F1. Result depends on the margin (0 -> 7 features, 0.001-0.002 -> 3, >=0.005 -> 2); see `selection_sensitivity.csv`.
- Holdout (touched once): F1 0.6414 baseline vs 0.6415 optimized; PR-AUC 0.6346 vs 0.6332; accuracy 0.8524 vs 0.8484.
- Paper's 60:40 method re-run: F1 0.6418 vs 0.6410; PR-AUC 0.6342 vs 0.6341.
- Interpretation: ranking quality (PR-AUC/ROC-AUC) is essentially maintained with 3 of 9 features; at the fixed 0.5 threshold the 3-feature model trades some precision/accuracy for recall. Training time falls ~20%. This is "maintained", not "improved".
- SMOTE vs none: SMOTE raises recall (0.72 vs 0.55) and lowers precision/accuracy; PR-AUC unchanged. Sequential vs standard scaling: no meaningful difference (tree models are scale-invariant).
- Caveat: choosing among 63 subsets on the same folds is slightly optimistic; the holdout is the check. Sample-based results only.

## Design decisions
- **Leakage safety:** `data_cleaning.py` only does stateless operations (column drops, fixed-order `tenure` ordinal
  encoding, `off_net` sum). Imputation, scaling, Boruta, SMOTE and every feature-selection decision will be fitted on
  training folds only.
- **`off_net` rule** (paper silent on NaNs): default `impute_then_sum` - impute `tigo` and `orange` separately in each
  training fold, then sum in raw units. Alternatives `sum_min_count1` and `strict` are implemented and can be compared.
- **`tenure`** is kept as a candidate feature; whether Boruta rejects it will be reported, not assumed.
- Deliberate deviation from the paper's description will be documented at the reproduction stage (leakage-safe order).

## Compute note
Developed on 1 CPU / 3 GB RAM. Profiling of the full file works; the heavy experiments (iterative imputation,
Boruta, RandomizedSearchCV, SHAP on millions of rows) will support a labelled development sample and full-data runs
(Colab-ready scripts).

## Limitations (read before presenting)
- All results are from a 200k-row stratified sample; full-data behaviour (including Boruta's treatment of `tenure`) is untested.
- The paper's ~0.96 accuracy is not reproduced by a leakage-safe pipeline; the leakage diagnostic is consistent with, but does not prove, target leakage in the paper.
- The optimized 3-feature subset *maintains* ranking metrics (PR-AUC / ROC-AUC, F1) but does not improve them; accuracy and precision at threshold 0.5 are slightly lower, recall higher.
- The subset choice depends on a pre-specified margin (see `selection_sensitivity.csv`); choosing among 63 subsets on the same folds is mildly optimistic, the holdout is the check.
- Ensemble SHAP is a weighted average of per-model log-odds SHAP values, an approximation of the probability-space vote.
- The Model Training page rebuilds a fold cache (about 75 s) the first time it is used.
- Pages were tested with Streamlit's headless AppTest and a server start; layouts were not visually inspected in a browser.
