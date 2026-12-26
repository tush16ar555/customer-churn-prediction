"""Compare logistic regression and XGBoost at predicting customer churn.

Reads the churn_features table that dbt builds, tunes both models with the same
cross-validation folds, then scores each once on customers held out from tuning.
Writes reports/metrics.json, reports/holdout_predictions.csv, the charts and the models.
"""
import json
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedKFold,
                                     cross_val_predict, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import DMatrix, XGBClassifier

import plots

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
CONTACT_SHARE = 0.20  # the retention team is assumed to have time to call 1 customer in 5
CATEGORICAL = ["contract_type", "internet_type", "payment_method"]
NUMERIC = ["tenure_months", "monthly_charge", "charge_vs_average"]
FLAGS = ["has_partner", "has_dependents", "has_phone", "has_multiple_lines",
         "has_online_security", "has_online_backup", "has_device_protection",
         "has_tech_support", "has_streaming_tv", "has_streaming_movies", "is_paperless"]
FEATURES = CATEGORICAL + NUMERIC + FLAGS


def load_features():
    with duckdb.connect(str(ROOT / "build" / "churn.duckdb"), read_only=True) as con:
        # A fixed row order keeps the split the same on every run.
        return con.sql("select * from churn_features order by customer_id").df()


def split(df):
    return train_test_split(df, test_size=0.2, stratify=df["is_churned"], random_state=SEED)


def build_pipeline(model):
    """Preprocessing sits inside the pipeline so each CV fold fits it on its own training part."""
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(drop="first", sparse_output=False), CATEGORICAL),
        ("num", StandardScaler(), NUMERIC),
        ("flag", "passthrough", FLAGS),
    ], verbose_feature_names_out=False)
    return Pipeline([("prep", prep), ("model", model)])


def make_searches(cv):
    """Both models are tuned on ROC AUC with the same folds."""
    logistic = GridSearchCV(
        build_pipeline(LogisticRegression(max_iter=2000)),
        {"model__alpha": [0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000]},  # higher = simpler model
        scoring="roc_auc", cv=cv, n_jobs=-1)
    xgboost = RandomizedSearchCV(
        build_pipeline(XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=1)),
        {"model__n_estimators": randint(100, 700),
         "model__learning_rate": loguniform(0.01, 0.2),
         "model__max_depth": randint(2, 7),
         "model__min_child_weight": randint(1, 20),
         "model__subsample": uniform(0.6, 0.4),
         "model__colsample_bytree": uniform(0.5, 0.5),
         "model__reg_lambda": loguniform(0.1, 20)},
        n_iter=60, scoring="roc_auc", cv=cv, random_state=SEED, n_jobs=-1)
    return {"Logistic regression": logistic, "XGBoost": xgboost}


def best_f1_threshold(y, p):
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def top_share(y, p, share=CONTACT_SHARE):
    """What happens if we contact only the highest-scored share of customers."""
    y = np.asarray(y)
    n = int(round(len(y) * share))
    caught = int(y[np.argsort(-np.asarray(p), kind="stable")[:n]].sum())
    return {"contacted": n, "churners_reached": caught,
            "share_of_all_churners": caught / int(y.sum()),
            "churn_rate_in_group": caught / n,
            "lift": (caught / n) / y.mean()}


def holdout_metrics(y, p, threshold):
    flagged = p >= threshold
    return {"roc_auc": roc_auc_score(y, p),
            "average_precision": average_precision_score(y, p),
            "brier": brier_score_loss(y, p),
            "threshold": threshold,
            "precision": precision_score(y, flagged),
            "recall": recall_score(y, flagged),
            "f1": f1_score(y, flagged),
            "top_20_percent": top_share(y, p)}


def bootstrap_auc(y, p_a, p_b, n=2000):
    """95% intervals for each AUC and for their difference (b - a), same resample for both."""
    rng = np.random.default_rng(SEED)
    y = np.asarray(y)
    rows = []
    while len(rows) < n:
        i = rng.integers(0, len(y), len(y))
        a, b = roc_auc_score(y[i], p_a[i]), roc_auc_score(y[i], p_b[i])
        rows.append((a, b, b - a))
    low, high = np.percentile(rows, [2.5, 97.5], axis=0)
    return [[float(l), float(h)] for l, h in zip(low, high)]


def subgroup_check(test, y, p, threshold):
    """Is the model worse for some groups? These two columns are never model inputs."""
    out = {}
    for col in ["gender", "is_senior"]:
        for value in sorted(test[col].unique()):
            m = (test[col] == value).to_numpy()
            out[f"{col}={value}"] = {
                "customers": int(m.sum()), "churn_rate": float(y[m].mean()),
                "roc_auc": roc_auc_score(y[m], p[m]),
                "recall": recall_score(y[m], p[m] >= threshold)}
    return out


def explain(fitted):
    """Odds ratios for logistic regression, mean absolute SHAP values for XGBoost."""
    lr = fitted["Logistic regression"]
    names = lr.named_steps["prep"].get_feature_names_out()
    odds = pd.Series(np.exp(lr.named_steps["model"].coef_[0]), index=names)
    return names, odds.sort_values(ascending=False)


def shap_importance(xgb, X, names):
    # XGBoost computes SHAP values itself; the last column is the baseline, not a feature.
    contributions = xgb.named_steps["model"].get_booster().predict(
        DMatrix(xgb.named_steps["prep"].transform(X)), pred_contribs=True)[:, :-1]
    by_column = pd.DataFrame(contributions, columns=names)
    # Add the one-hot columns of a category back together before averaging.
    source = [next((c for c in CATEGORICAL if n.startswith(c + "_")), n) for n in names]
    by_feature = by_column.T.groupby(source).sum().T
    return by_feature.abs().mean().sort_values(ascending=False)


def main():
    df = load_features()
    train, test = split(df)
    X_train, y_train = train[FEATURES], train["is_churned"].astype(int).to_numpy()
    X_test, y_test = test[FEATURES], test["is_churned"].astype(int).to_numpy()
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    fitted, probs, metrics = {}, {}, {}
    for name, search in make_searches(cv).items():
        search.fit(X_train, y_train)
        fitted[name] = search.best_estimator_
        # The cut-off is picked on out-of-fold training predictions, never on the test set.
        oof = cross_val_predict(search.best_estimator_, X_train, y_train, cv=cv,
                                method="predict_proba", n_jobs=-1)[:, 1]
        probs[name] = search.predict_proba(X_test)[:, 1]
        i = search.best_index_
        metrics[name] = {
            "best_params": {k.removeprefix("model__"): round(float(v), 4)
                            for k, v in search.best_params_.items()},
            "cv_roc_auc_mean": search.cv_results_["mean_test_score"][i],
            "cv_roc_auc_sd": search.cv_results_["std_test_score"][i],
            "holdout": holdout_metrics(y_test, probs[name], best_f1_threshold(y_train, oof))}

    p_lr, p_xgb = probs["Logistic regression"], probs["XGBoost"]
    ci_lr, ci_xgb, ci_diff = bootstrap_auc(y_test, p_lr, p_xgb)
    # Baseline: rank customers by the churn rate of their contract type alone.
    contract_rate = train.groupby("contract_type")["is_churned"].mean()
    p_rule = test["contract_type"].map(contract_rate).to_numpy(dtype=float)
    names, odds = explain(fitted)
    shap = shap_importance(fitted["XGBoost"], X_test, names)

    result = {
        "data": {"customers": len(df), "churn_rate": float(df["is_churned"].mean()),
                 "train": len(train), "holdout": len(test), "holdout_churners": int(y_test.sum())},
        "models": metrics,
        "contract_type_only_roc_auc": roc_auc_score(y_test, p_rule),
        "bootstrap_95": {"Logistic regression": ci_lr, "XGBoost": ci_xgb,
                         "XGBoost minus logistic regression": ci_diff},
        "subgroups_logistic_regression": subgroup_check(
            test, y_test, p_lr, metrics["Logistic regression"]["holdout"]["threshold"]),
        "logistic_odds_ratios": odds.round(3).to_dict(),
        "xgboost_mean_abs_shap": shap.astype(float).round(3).to_dict(),
    }
    reports = ROOT / "reports"
    (reports / "metrics.json").write_text(
        json.dumps(result, indent=2, default=float) + "\n")
    pd.DataFrame({"customer_id": test["customer_id"], "is_churned": y_test,
                  "p_logistic": p_lr.round(4), "p_xgboost": p_xgb.round(4)}).to_csv(
        reports / "holdout_predictions.csv", index=False)
    joblib.dump(fitted, ROOT / "build" / "models.joblib")

    plots.gains(y_test, probs, CONTACT_SHARE, reports / "figures" / "gains.png")
    plots.calibration(y_test, probs, reports / "figures" / "calibration.png")
    plots.drivers(shap, reports / "figures" / "xgboost_drivers.png")

    for name, m in metrics.items():
        h = m["holdout"]
        print(f"{name:20s} CV AUC {m['cv_roc_auc_mean']:.3f}  holdout AUC {h['roc_auc']:.3f}  "
              f"AP {h['average_precision']:.3f}  top 20% reaches "
              f"{h['top_20_percent']['share_of_all_churners']:.0%} of churners")


if __name__ == "__main__":
    main()
