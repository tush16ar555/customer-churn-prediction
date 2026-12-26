"""Run after dbt and train.py: checks the split, the inputs and the reported numbers."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import train as t  # noqa: E402


@pytest.fixture(scope="module")
def df():
    return t.load_features()


@pytest.fixture(scope="module")
def reported():
    return (json.loads((ROOT / "reports/metrics.json").read_text()),
            pd.read_csv(ROOT / "reports/holdout_predictions.csv"))


def test_no_customer_is_in_both_train_and_holdout(df):
    train, test = t.split(df)
    assert not set(train["customer_id"]) & set(test["customer_id"])
    assert len(train) + len(test) == len(df)


def test_split_is_repeatable_and_matches_saved_predictions(df, reported):
    _, test = t.split(df)
    assert list(test["customer_id"]) == list(reported[1]["customer_id"])


def test_outcome_and_personal_columns_are_not_features():
    assert not {"is_churned", "customer_id", "gender", "is_senior"} & set(t.FEATURES)


def test_every_table_column_is_accounted_for(df):
    assert set(df.columns) == set(t.FEATURES) | {"customer_id", "gender", "is_senior", "is_churned"}
    assert not df.isna().any().any()


def test_top_share_on_a_small_example():
    y = np.array([1, 0, 0, 0, 1, 0, 0, 0, 0, 0])
    p = np.array([.9, .8, .1, .1, .2, .1, .1, .1, .1, .1])
    r = t.top_share(y, p, share=0.2)
    assert (r["contacted"], r["churners_reached"], r["share_of_all_churners"]) == (2, 1, 0.5)
    assert r["lift"] == pytest.approx(2.5)


@pytest.mark.parametrize("name,col", [("Logistic regression", "p_logistic"), ("XGBoost", "p_xgboost")])
def test_reported_auc_can_be_recomputed_from_predictions(reported, name, col):
    metrics, preds = reported
    auc = roc_auc_score(preds["is_churned"], preds[col])
    assert auc == pytest.approx(metrics["models"][name]["holdout"]["roc_auc"], abs=5e-4)
