"""Exercise the new page and the existing prediction route using the bundled artifacts."""
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.config import ROOT
from src.evidence import corpus, retrieve
from src.paired import RUN


def test_retrieve_measured_results():
    docs = corpus(pd.read_csv(RUN / "metrics.csv"), pd.read_parquet(RUN / "cases.parquet"))
    for query, expected in [("How many churners did each model miss?", "FN"),
                            ("false alarms", "FP"), ("F1", "F1"), ("data split", "split")]:
        assert expected in [d[0] for d in retrieve(query, docs)]
    assert not retrieve("approved discount policy", docs)


def test_pages_and_predictions():
    ui = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    for page in sorted((ROOT / "pages").glob("*.py")):
        ui.switch_page("pages/" + page.name).run()
        assert not ui.exception, (page.name, [e.message for e in ui.exception])
        assert ui.title, page.name
    ui.switch_page("pages/customer_prediction.py").run()
    ui.button[0].click().run()
    assert not ui.exception and any(m.label == "Prediction" for m in ui.metric)
    ui.switch_page("pages/paired_comparison.py").run()
    ui.radio[0].set_value("Live prediction").run()
    ui.number_input[0].set_value(33).run()
    ui.button[0].click().run()
    assert not ui.exception
    assert any(h.value == "Models disagree" for h in ui.subheader)
    assert list(ui.dataframe[1].value.prediction) == ["Churn", "No churn"]
    ui.radio[1].set_value("Enter customer details").run()
    ui.button[0].click().run()
    assert not ui.exception and len(ui.dataframe[0].value) == 2
    ui.radio[0].set_value("Inspect errors").run()
    assert len(ui.dataframe[1].value) > 0
    ui.radio[0].set_value("Search evidence").run()
    ui.text_input[0].input("false alarms").run()
    ui.button[0].click().run()
    assert not ui.exception and any("3,989" in m.value for m in ui.markdown)
