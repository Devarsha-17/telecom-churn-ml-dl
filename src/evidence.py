"""Search a small corpus of attributable findings. Optionally select excerpts with local Ollama."""
import json
from urllib.request import Request, urlopen

from sklearn.feature_extraction.text import TfidfVectorizer
from .paired import DL, ML, QUALITY


def corpus(metrics, cases):
    documents = [
        ("paper", "Base paper, Asif et al. 2025, sections 3–4", "The Expresso churn study uses a soft vote over XGBoost, CatBoost and LightGBM. The authors report 96.44% accuracy on their own experiment."),
        ("split", "run.json and the saved split indices", "The project uses 200,000 sampled customers. The neural network fits on 144,000 and validates on 16,000 development rows. Both models are evaluated on the same 40,000 holdout rows."),
        ("model", "scripts/build_comparison.py", "The deep model is a feedforward multilayer perceptron with 64 and 32 hidden units, ReLU activations and an Adam optimizer. It receives eleven numeric customer fields before internal preprocessing."),
    ]
    rows = metrics.set_index("Model")
    for metric, meaning in zip(QUALITY, [
        "overall fraction of correct predictions", "fraction of positive predictions that actually churned",
        "fraction of actual churners detected", "harmonic mean of churn precision and recall",
        "ranking churners ahead of non-churners", "precision across recall levels",
    ]):
        values = rows[metric]
        documents.append((metric, "Paired holdout metrics.csv",
                          f"{metric} measures {meaning}. Optimized ML scored {values[ML]:.4f} and the deep network scored {values[DL]:.4f}."))
    n = int(cases.outcome.str.startswith("Only").sum())
    documents.append(("agreement", "cases.parquet", f"The models disagree on {n:,} of {len(cases):,} holdout rows at the 0.5 threshold. The inspection page shows which model was correct."))
    for col, meaning in [("FP", "false alarms"), ("FN", "missed churners")]:
        documents.append((col, "Paired holdout metrics.csv", f"For {meaning}, ML recorded {int(rows.loc[ML,col]):,} and DL recorded {int(rows.loc[DL,col]):,}."))
    return documents


def retrieve(question, documents):
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    terms = {"FN": "miss missed false negative undetected churners miss",
             "FP": "false positive false alarm incorrectly flagged",
             "agreement":"agree disagree disagreement agree",
             "split":"training validation testing split", "model":"neural architecture layers"}
    vectors = vectorizer.fit_transform([d[0] + " " + terms.get(d[0], "") + " " + d[2] for d in documents])
    scores = (vectors @ vectorizer.transform([question]).T).toarray().ravel()
    return [documents[i] for i in scores.argsort()[::-1][:3] if scores[i] >= .12]


def select_excerpts(question, matches, model):
    # Only verified excerpts can be displayed. The optional generator selects their IDs.
    prompt = ("Select the evidence that directly answers the question. Return JSON with an 'ids' array "
              "of zero or more of the supplied identifiers. An empty array means insufficient evidence.\n"
              + json.dumps({"question": question, "evidence": matches}))
    request = Request("http://127.0.0.1:11434/api/generate", headers={"Content-Type": "application/json"},
                      data=json.dumps(dict(model=model, prompt=prompt, stream=False, format="json",
                                           options={"temperature": 0})).encode())
    with urlopen(request, timeout=25) as response:
        decoded = json.loads(json.load(response)["response"])
    ids = decoded.get("ids") if isinstance(decoded, dict) else None
    if not isinstance(ids, list):
        raise ValueError("Local model returned an invalid evidence selection")
    return [d for d in matches if d[0] in ids]
