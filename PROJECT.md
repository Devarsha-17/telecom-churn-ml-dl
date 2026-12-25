# Telecom customer churn prediction

## Run the finished app

Extract the whole ZIP. Open the extracted folder containing `app.py` in VS Code. From that folder on Windows, run the following commands in PowerShell with Python 3.12 installed.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS or Linux use `python3.12 -m venv .venv` and substitute `.venv/bin/python` for the Windows executable. On macOS the original LightGBM library may require the OpenMP runtime. Open the local address printed by Streamlit. Select **ML vs DL**. The trained pipeline, saved ML models, sample, predictions and metrics are included. Installation requires internet access. Inference and the evidence search run locally.

## What the experiment answers

For the same Expresso customers, how do the existing optimized boosting ensemble and a newly trained two-hidden-layer neural network differ in churn detection, false alarms, ranking and inference cost?

**Origin.** The ML code, trained ensembles, dataset sample and holdout assignment come from [Harshi-Explorer's repository at the source revision](https://github.com/Harshi-Explorer/telecom-churn-prediction/tree/a35425d79632fce3554079177fc83b33c8fa5de3). The base paper uses the Expresso Churn Prediction Challenge data and defines churn as 90 consecutive days without transactions. Its published XAI-Churn TriBoost accuracy is 96.44% on its own experimental setup. The paper also uses SHAP and LIME. [Asif, Arif & Mukheimer (2025)](https://doi.org/10.1016/j.rineng.2025.104629)

**Comparison protocol.** The repository supplies a 200,000-row stratified sample, 160,000 development positions and 40,000 test positions. The new pipeline fits on 144,000 development rows and chooses the checkpoint on the other 16,000 by validation log loss, with a fixed seed of 42. The test order comes from the existing holdout indices. The verification script compares both saved pipelines' probabilities and decisions against every archived output row. Row numbers identify positions in this specific sample. Each case has one observed binary outcome. Generalization to other operators, periods and populations requires independent data.

| Property | Existing optimized ML | New DL |
|---|---|---|
| Raw inputs | 11 cleaned numeric fields | Same 11 fields |
| Preprocessing | Fitted iterative imputation, off-network call feature, sequential scaling | Log1p, training medians, missingness indicators, standardization |
| Estimator inputs | Top-up amount, data volume and regularity after preprocessing | Transformed raw fields and fitted missingness indicators |
| Estimator | XGBoost, CatBoost and LightGBM with vote weights 2, 1 and 3 | Dense MLP with 64 and 32 ReLU units, Adam and binary output |
| Imbalance handling | Training-only SMOTE | Observed class frequencies |
| Decision rule | Churn probability ≥ 0.5 | Same |

These are comparisons of complete deployable pipelines. Feature sets, training balance and selected operating points can each affect results. An architecture-only study would also need matched-feature and matched-sampling experiments.

## Measured results

| At threshold 0.5 | Optimized ML | Deep MLP |
|---|---:|---:|
| Accuracy | 84.84% | 86.45% |
| Churn precision | 57.63% | 66.73% |
| Churn recall | 72.33% | 55.31% |
| Churn F1 | 0.6415 | 0.6048 |
| ROC-AUC | 0.8957 | 0.8980 |
| Average precision | 0.6332 | 0.6349 |
| Actual churners identified | 5,426 | 4,149 |
| False alarms | 3,989 | 2,069 |

Of 7,502 actual churners, ML caught 1,277 more. DL raised 1,920 fewer false alarms. They disagreed on 3,245 cases, with 1,944 decided correctly by DL and 1,301 by ML. Both were wrong on 4,121. The dashboard includes confusion matrices, ROC and PR curves, a Brier score, paired 95% bootstrap intervals, stored pipeline sizes, fit times and warmed inference latency. The latest full-precision results are under `results/paired_comparison/`. Lower Brier score is better. Training times use the environments and timing boundaries described in the app. Latency varies by host and load.

**Project contribution.** The user can fix the number of customers a team can contact and measure how many actual churners each model identifies at that same budget. They can then inspect the customer rows where each pipeline succeeds alone and perturb each input to see how the predictions respond. This extends the original application's feature-selection and explanation work. The retrospective analysis estimates identification performance. Measuring prevented churn requires observed intervention outcomes.

## Architecture and UML

```mermaid
flowchart TD
    A["Saved sample and split indices"] --> B["Development rows"]
    A --> C["Held-out rows"]
    B --> D["Fit and validate deep MLP"]
    D --> E["DL pipeline"]
    F["Existing optimized ML pipeline"] --> G["Score the holdout"]
    E --> G
    C --> G
    G --> H["Paired metrics and case records"]
    H --> I["Streamlit evaluation and evidence search"]
    J["Customer input"] --> K["Live comparison"]
    E --> K
    F --> K
```

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit
    participant ML as ML pipeline
    participant DL as DL pipeline
    User->>UI: Submit customer fields
    UI->>ML: Score numeric raw row
    ML-->>UI: Churn probability
    UI->>DL: Score same raw row
    DL-->>UI: Churn probability
    UI-->>User: Decisions, timings and agreement
```

## File-by-file changes

| Path | Responsibility |
|---|---|
| app.py, pages/overview.py | Register the comparison page and link to it from the original home page |
| src/explain.py | Load the existing saved ML pipeline through Streamlit's resource cache |
| src/paired.py | Standard prediction output, latency timing, paired outcomes, metrics and bootstrap intervals |
| scripts/build_comparison.py | Validate the split, fit the MLP, record its checkpoint, evaluate the holdout and save provenance |
| scripts/verify_comparison.py | Rescore the full holdout and time warmed single-row calls |
| pages/paired_comparison.py | Evaluation charts, fixed-budget analysis, live input, sensitivity and error inspection |
| src/evidence.py | Retrieve grounded project findings and optionally select passages with a local language model |
| models/deep_mlp/pipeline.joblib | Trained MLP and fitted preprocessing |
| results/paired_comparison/ | Per-row outputs, full-precision metrics, intervals, latency, run metadata and input hashes |
| tests/test_paired_app.py | Page, prediction, error-inspection and evidence retrieval checks |
| PROJECT.md, README.md | Run instructions, experiment design, source attribution and project entry point |

The original requirements pin scikit-learn 1.8.0, which supports the neural model used here. The extension uses the existing dependencies, without a second DL runtime. The full raw challenge CSV is needed only for upstream raw-data experiments. Keep the saved models and requirements together.

## Reproduce or verify

Run these in the project environment. The build command overwrites the generated DL model and paired results. The verification command refreshes timing measurements.

```bash
python scripts/build_comparison.py
python scripts/verify_comparison.py
python -m pytest -q
```

The paired benefit at one threshold can differ from the ranking benefit at a fixed contact budget. The paired interval quantifies holdout sampling variation conditional on these fitted models. It excludes variation due to retraining. The existing ML and DL pipelines use different training procedures. An external test set and repeated training seeds would extend this study.

## Optional evidence questions

Search evidence locally by asking about recall, false alarms, disagreements or the split. TF-IDF retrieves excerpts from the measured outputs and a paper summary. Every passage has a source. On a machine already running Ollama with a local model, set `CHURN_OLLAMA_MODEL` to the installed model name before launching Streamlit. That enables local language-model selection among the retrieved excerpts. The UI limits output to those excerpts. The retrieval-only path works with the supplied package. The optional Ollama path needs a running model for end-to-end verification.

## Presentation checks

1. Open **Evaluation** and verify that the test set contains 40,000 rows and 7,502 churners. Read the diagonal of each confusion matrix as correct predictions.
2. Open **Live prediction**. Holdout position 30 is an actual non-churner where DL is correct. Position 33 is an actual churner where ML is correct. The input form takes holdout position, while the inspection table displays the sample row.
3. Compare precision and recall at the fixed threshold. Then compare churners found at the same outreach budget.
4. Keep the paper's 96.44% result labelled as a literature reference. Use the measured CSV for your project's reported performance.
5. Record hardware when quoting latency. Present model sensitivity as a change in predicted risk. A discount's actual retention effect needs separate evidence.
