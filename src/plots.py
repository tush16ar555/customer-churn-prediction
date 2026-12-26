"""Charts for the README."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve

COLORS = {"Logistic regression": "#257de0", "XGBoost": "#f47230"}
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def _axes(title):
    fig, ax = plt.subplots(figsize=(7, 4.6), dpi=150)
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold", pad=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def gains(y, probs, share, path):
    fig, ax = _axes("Share of churners reached by calling the riskiest customers first")
    x = np.arange(len(y) + 1) / len(y) * 100
    for name, p in probs.items():
        reached = np.concatenate([[0], np.cumsum(y[np.argsort(-p, kind="stable")])]) / y.sum() * 100
        ax.plot(x, reached, color=COLORS[name], linewidth=2, label=name)
    ax.plot([0, 100], [0, 100], color=MUTED, linewidth=1.5, dashes=(6, 4), label="Random order")
    ax.axvline(share * 100, color=AXIS, linewidth=1)
    ax.text(share * 100 + 1, 3, f"{share:.0%} contacted", color=MUTED, fontsize=9)
    ax.set(xlim=(0, 100), ylim=(0, 102))
    ax.set_xlabel("Customers contacted (%)", color=MUTED)
    ax.set_ylabel("Churners reached (%)", color=MUTED)
    ax.legend(frameon=False, labelcolor=INK, loc="lower right")
    _save(fig, path)


def calibration(y, probs, path):
    fig, ax = _axes("Predicted risk against actual churn, in ten equal-sized groups")
    for name, p in probs.items():
        actual, predicted = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(predicted * 100, actual * 100, color=COLORS[name], linewidth=2, marker="o",
                markersize=7, markeredgecolor="white", label=name)
    ax.plot([0, 100], [0, 100], color=MUTED, linewidth=1.5, dashes=(6, 4), label="Perfect match")
    ax.set(xlim=(0, 100), ylim=(0, 100))
    ax.set_xlabel("Average predicted risk (%)", color=MUTED)
    ax.set_ylabel("Customers who churned (%)", color=MUTED)
    ax.legend(frameon=False, labelcolor=INK, loc="upper left")
    _save(fig, path)


def drivers(shap, path, top=10):
    fig, ax = _axes("What moves the XGBoost prediction most")
    s = shap.head(top)[::-1]
    ax.barh([n.replace("_", " ") for n in s.index], s.values, height=0.55, color=COLORS["XGBoost"])
    for i, v in enumerate(s.values):
        ax.text(v + s.max() * 0.01, i, f"{v:.2f}", va="center", color=INK, fontsize=9)
    ax.grid(visible=False)
    ax.spines["bottom"].set_visible(False)
    ax.set_xticks([])
    ax.set_xlabel("Mean absolute SHAP value (log-odds)", color=MUTED)
    _save(fig, path)
