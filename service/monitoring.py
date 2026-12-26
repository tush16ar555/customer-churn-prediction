"""Input drift: do the customers being scored still look like the training customers?

Uses the population stability index (PSI). Usual rule of thumb: under 0.10 is stable,
0.10 to 0.25 is worth a look, above 0.25 means the mix has clearly changed.
"""
import numpy as np
import pandas as pd

MIN_ROWS = 100  # PSI is mostly noise on small samples
WATCH, DRIFTED = 0.10, 0.25


def psi(expected, actual):
    expected, actual = (np.clip(np.asarray(x, dtype=float), 1e-4, None) for x in (expected, actual))
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def shares(values, reference):
    """Share of rows per category, or per fifth of the reference data for numbers."""
    if pd.api.types.is_numeric_dtype(reference) and not pd.api.types.is_bool_dtype(reference):
        edges = np.unique(np.quantile(reference, [0.2, 0.4, 0.6, 0.8]))
        bins = np.searchsorted(edges, np.asarray(values, dtype=float), side="right")
        return np.bincount(bins, minlength=len(edges) + 1) / len(values)
    levels = sorted(reference.unique())
    return pd.Series(values).value_counts(normalize=True).reindex(levels, fill_value=0).to_numpy()


def status(value):
    return "drifted" if value > DRIFTED else "watch" if value > WATCH else "stable"


def drift_report(rows, reference):
    """Compare scored rows with the reference, column by column, largest change first."""
    if len(rows) < MIN_ROWS:
        return {"rows": len(rows), "status": "not enough data", "needed": MIN_ROWS, "features": []}
    features = []
    for col in reference.columns:
        value = psi(shares(reference[col], reference[col]), shares(rows[col], reference[col]))
        features.append({"feature": col, "psi": round(value, 3), "status": status(value)})
    features.sort(key=lambda f: -f["psi"])
    return {"rows": len(rows), "status": features[0]["status"], "features": features}
