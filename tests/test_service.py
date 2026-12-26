"""Checks the API against the models, its input rules and the drift monitor."""
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from service import app as s  # noqa: E402

client = TestClient(s.app)
NEW_FIBER = {"contract_type": "Month-to-month", "internet_type": "Fiber optic",
             "payment_method": "Electronic check", "tenure_months": 2}


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_api_gives_the_same_risk_as_the_models():
    rows = s.HOLDOUT.head(25)
    for i, row in enumerate(rows[s.t.FEATURES].to_dict("records")):
        body = {k: (float(v) if k in ("monthly_charge", "charge_vs_average") else v) for k, v in row.items()}
        r = client.post("/predict", json=body)
        assert r.status_code == 200, r.text
        for name in s.MODELS:
            assert r.json()["churn_risk"][name] == pytest.approx(s.HOLDOUT_P[name][i], abs=1e-4)


def test_risk_moves_the_right_way():
    risky = client.post("/predict", json=NEW_FIBER).json()
    loyal = client.post("/predict", json={**NEW_FIBER, "contract_type": "Two year", "tenure_months": 60}).json()
    for name in s.MODELS:
        assert risky["churn_risk"][name] > 0.5 > 0.2 > loyal["churn_risk"][name]


def test_reasons_add_up_to_the_score():
    r = client.post("/predict", json=NEW_FIBER).json()
    lr = s.MODELS["Logistic regression"].named_steps["model"]
    average = lr.intercept_[0] + s.AVERAGE_INPUT @ lr.coef_[0]
    score = average + sum(x["log_odds"] for x in r["reasons"])
    assert 1 / (1 + np.exp(-score)) == pytest.approx(r["churn_risk"]["Logistic regression"], abs=2e-3)


@pytest.mark.parametrize("change", [
    {"tenure_months": -1}, {"tenure_months": 500}, {"contract_type": "Weekly"}, {"surprise": 1},
    {"internet_type": "None", "has_tech_support": True},
    {"has_phone": False, "has_multiple_lines": True},
    {"internet_type": "None", "has_phone": False}])
def test_bad_input_is_refused(change):
    assert client.post("/predict", json={**NEW_FIBER, **change}).status_code == 422


def test_monitor_separates_usual_from_changed_customers():
    usual = client.get("/monitoring/example?mix=usual").json()
    changed = client.get("/monitoring/example?mix=changed").json()
    assert usual["status"] == "stable"
    assert changed["status"] == "drifted"
    assert {"tenure_months", "internet_type"} & {f["feature"] for f in changed["features"][:3]}


def test_live_monitor_waits_for_enough_requests():
    s.recent.clear()
    client.post("/predict", json=NEW_FIBER)
    assert client.get("/monitoring").json()["status"] == "not enough data"
    for _ in range(99):
        client.post("/predict", json=NEW_FIBER)
    assert client.get("/monitoring").json()["status"] == "drifted"
