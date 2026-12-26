"""Churn prediction API, with a small page to try it and a drift monitor.

Start it from the project root, after run.sh: uvicorn service.app:app --port 7860
"""
import sys
from collections import deque
from pathlib import Path
from threading import Lock
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import train as t  # noqa: E402

from service.monitoring import drift_report  # noqa: E402

ADD_ONS = ["has_online_security", "has_online_backup", "has_device_protection",
           "has_tech_support", "has_streaming_tv", "has_streaming_movies"]
SERVICES = ["has_phone", "has_multiple_lines", *ADD_ONS]
# Price is almost fully set by the services, so their weights are only shown together.
REASONS = {
    "Tenure": ["tenure_months"],
    "Contract": ["contract_type"],
    "Services and price": ["internet_type", "monthly_charge", "charge_vs_average", *SERVICES],
    "Payment and billing": ["payment_method", "is_paperless"],
    "Household": ["has_partner", "has_dependents"],
}

MODELS = joblib.load(ROOT / "build" / "models.joblib")
FEATURES_TABLE = t.load_features()
TRAIN, HOLDOUT = t.split(FEATURES_TABLE)
HOLDOUT_Y = HOLDOUT["is_churned"].astype(int).to_numpy()
HOLDOUT_P = {name: m.predict_proba(HOLDOUT[t.FEATURES])[:, 1] for name, m in MODELS.items()}


def price_inputs(df):
    X = df[SERVICES].astype(float)
    return X.assign(dsl=(df["internet_type"] == "DSL").astype(float),
                    fiber=(df["internet_type"] == "Fiber optic").astype(float))


PRICE = LinearRegression().fit(price_inputs(TRAIN), TRAIN["monthly_charge"].astype(float))
AVERAGE_INPUT = MODELS["Logistic regression"].named_steps["prep"].transform(
    TRAIN[t.FEATURES]).astype(float).mean(axis=0)

# Only the model inputs of recent requests are kept, in memory, for the drift report.
recent, recent_lock = deque(maxlen=1000), Lock()


class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    contract_type: Literal["Month-to-month", "One year", "Two year"]
    internet_type: Literal["DSL", "Fiber optic", "None"]
    payment_method: Literal["Electronic check", "Mailed check", "Bank transfer (automatic)",
                            "Credit card (automatic)"]
    tenure_months: int = Field(ge=0, le=72, description="The training data stops at 72 months")
    monthly_charge: float | None = Field(
        None, ge=15, le=125, description="Estimated from the services if left out")
    charge_vs_average: float = Field(0, ge=-25, le=25)
    has_partner: bool = False
    has_dependents: bool = False
    has_phone: bool = True
    has_multiple_lines: bool = False
    has_online_security: bool = False
    has_online_backup: bool = False
    has_device_protection: bool = False
    has_tech_support: bool = False
    has_streaming_tv: bool = False
    has_streaming_movies: bool = False
    is_paperless: bool = False

    @model_validator(mode="after")
    def services_must_fit_together(self):
        if self.internet_type == "None" and any(getattr(self, a) for a in ADD_ONS):
            raise ValueError("internet add-ons need an internet service")
        if self.has_multiple_lines and not self.has_phone:
            raise ValueError("multiple lines need a phone service")
        if self.internet_type == "None" and not self.has_phone:
            raise ValueError("a customer needs a phone or an internet service")
        return self


def reasons(row):
    """How far each group of facts moves the logistic regression score from an average customer."""
    pipe = MODELS["Logistic regression"]
    prep = pipe.named_steps["prep"]
    push = (prep.transform(row).astype(float)[0] - AVERAGE_INPUT) * pipe.named_steps["model"].coef_[0]
    names = prep.get_feature_names_out()
    out = [{"reason": label, "log_odds": round(float(sum(
                v for n, v in zip(names, push) if any(n == c or n.startswith(c + "_") for c in cols))), 3)}
           for label, cols in REASONS.items()]
    return sorted(out, key=lambda r: -abs(r["log_odds"]))


app = FastAPI(title="Customer churn prediction", version="1.0.0")


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(ROOT / "service" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "models": list(MODELS), "training_customers": len(TRAIN)}


@app.post("/predict")
def predict(customer: Customer):
    row = pd.DataFrame([customer.model_dump()])
    if customer.monthly_charge is None:
        row["monthly_charge"] = float(PRICE.predict(price_inputs(row))[0])
    row = row[t.FEATURES]
    risk = {name: float(m.predict_proba(row)[0, 1]) for name, m in MODELS.items()}
    with recent_lock:
        recent.append(row.iloc[0].to_dict())
    p = risk["Logistic regression"]
    return {"churn_risk": {k: round(v, 4) for k, v in risk.items()},
            "average_churn_rate": round(float(TRAIN["is_churned"].mean()), 4),
            "riskier_than": round(float((HOLDOUT_P["Logistic regression"] < p).mean()), 4),
            "monthly_charge": round(float(row["monthly_charge"].iloc[0]), 2),
            "reasons": reasons(row)}


@app.get("/campaign")
def campaign():
    """Churners reached among held-out customers at each whole percent contacted."""
    n = [int(round(len(HOLDOUT_Y) * k / 100)) for k in range(101)]
    reached = {}
    for name, p in HOLDOUT_P.items():
        total = np.concatenate([[0], np.cumsum(HOLDOUT_Y[np.argsort(-p, kind="stable")])])
        reached[name] = [int(total[i]) for i in n]
    return {"churners": int(HOLDOUT_Y.sum()), "contacted": n, "reached": reached}


@app.get("/monitoring")
def monitoring():
    """Drift report on the most recent real requests to /predict (up to 1,000)."""
    with recent_lock:
        rows = pd.DataFrame(list(recent))
    return {"source": "live requests", **drift_report(rows, TRAIN[t.FEATURES])}


@app.get("/monitoring/example")
def monitoring_example(mix: Literal["usual", "changed"] = "usual"):
    """The same report on 300 held-out customers: a random draw, or mostly new fiber customers."""
    if mix == "usual":
        rows = HOLDOUT.sample(300, random_state=t.SEED)
    else:
        new_fiber = (HOLDOUT["internet_type"] == "Fiber optic") & (HOLDOUT["tenure_months"] <= 24)
        rows = HOLDOUT.sample(300, random_state=t.SEED, weights=np.where(new_fiber, 8.0, 1.0))
    return {"source": f"example, {mix} mix", **drift_report(rows[t.FEATURES], TRAIN[t.FEATURES])}
