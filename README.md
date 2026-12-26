# Customer churn prediction

**[Try the live demo](https://customer-churn-prediction-r947.onrender.com)** (free hosting, so the first visit can take about a minute to load)

Which telecom customers are likely to leave, and does XGBoost find them better than logistic regression?

**Answer:** XGBoost ranks customers slightly better, but the gain is too small to matter for a retention campaign. If the team contacts the riskiest 20% of customers, both models reach about half of everyone who leaves, 2.5 times as many as contacting customers at random. I would use logistic regression because it is easier to explain.

## Results

Scored once on 1,409 customers kept out of training and tuning (374 of them churned).

| | Logistic regression | XGBoost |
|---|---|---|
| ROC AUC (95% interval) | 0.842 (0.820 to 0.862) | 0.849 (0.827 to 0.869) |
| Average precision (0.265 is chance) | 0.656 | 0.673 |
| Brier score (lower is better) | 0.137 | 0.134 |
| Churners reached by contacting the top 20% (282 customers) | 188 (50%) | 186 (50%) |
| Churn rate in that top 20% (27% overall) | 67% | 66% |
| Precision / recall at the best-F1 cut-off | 0.53 / 0.76 | 0.57 / 0.73 |

- XGBoost's AUC lead is 0.008, with a 95% interval of 0.001 to 0.014.
- Ranking customers by contract type alone gives an AUC of 0.734, so both models add a lot over a one-line rule.

![Churners reached](reports/figures/gains.png)

Both models' predicted risks are close to the actual churn rates:

![Calibration](reports/figures/calibration.png)

Tenure, contract type and internet type matter most:

![XGBoost drivers](reports/figures/xgboost_drivers.png)

## How it works

```
CSV -> dbt staging view -> star schema -> churn_features -> train.py -> reports/, service/
                           (DuckDB)
```

| Model | One row per | Contents |
|---|---|---|
| `stg_customers` | customer | Typed, renamed and cleaned columns |
| `dim_customer` | customer | Gender, senior status, partner, dependents |
| `dim_service_plan` | service and contract bundle (798) | Contract, internet type, add-ons |
| `fct_subscription` | customer | Tenure, charges, payment method, churn outcome |
| `churn_features` | customer | The table the models read |

dbt runs 19 data tests: unique keys, valid values, relationships between tables, and a check that no customer or churner is lost in the joins.

`src/train.py` then:

1. Splits customers 80/20, keeping the churn rate equal in both parts.
2. Tunes both models on ROC AUC with the same five cross-validation folds (10 settings for logistic regression, 60 for XGBoost).
3. Picks each cut-off from out-of-fold training predictions, so the holdout never influences it.
4. Scores the holdout once and bootstraps the 95% intervals.

## Prediction service

`service/` puts the models behind a FastAPI service with a page where anyone can try them.

| Address | What it does |
|---|---|
| `/` | Demo page: score a customer, plan a campaign, see drift |
| `POST /predict` | Risk from both models, and what pushed the score up or down |
| `GET /monitoring` | Drift report on the last 1,000 requests, kept in memory only |
| `GET /monitoring/example?mix=changed` | The same report on an example where the customer mix has shifted |
| `GET /health` | Status check for the host |

- Input that makes no sense, such as tech support without internet, is refused with a clear error.
- The monitor compares requests with the training data using the population stability index and flags features above 0.25. It waits for 100 requests, because smaller samples give false alarms.
- The Docker build rebuilds the tables, retrains both models and runs every test. If a test fails, no image is produced.

## Run it

Needs Python 3.13. Takes about 30 seconds after installation.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./run.sh
```

On Windows, use Git Bash or WSL.

Then start the service and open http://localhost:7860:

```bash
uvicorn service.app:app --port 7860
```

Or with Docker: `docker build -t churn . && docker run -p 7860:7860 churn`

## Limits

- **The data is a sample, not a live business.** IBM published it for demos: 7,043 customers, one snapshot.
- **There are no dates.** A real project would train on past months and test on a later one. This split is random, so live performance would probably be lower.
- **The drivers are patterns, not causes.** Customers on two-year contracts leave less, but that does not prove that moving someone to one would keep them.
- **The 20% contact rate is an assumption.** The right number depends on what a call costs and what a kept customer is worth.
- **Gender and senior status are not model inputs.** They are used only to check performance by group. Logistic regression's AUC is 0.84 for both women and men, 0.84 for non-seniors and 0.82 for the 234 seniors.

## Data

[Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv), from an IBM repository under the Apache 2.0 licence.
