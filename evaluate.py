"""Scores, confusion matrix and the learning curve."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
)

from prepare import LABELS  # noqa: E402


def score(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
        ),
    }


def save_confusion_matrix(y_true, y_pred, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=LABELS, ax=ax, colorbar=False, cmap="Blues"
    )
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Mean, min and max validation accuracy over seeds, per method and size."""
    return (
        results.groupby(["method", "size"])["val_accuracy"]
        .agg(mean="mean", min="min", max="max", runs="count")
        .reset_index()
    )


def save_learning_curve(results: pd.DataFrame, path: Path) -> None:
    summary = summarize(results)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for method, group in summary.groupby("method"):
        group = group.sort_values("size")
        ax.plot(group["size"], group["mean"], marker="o", label=method)
        ax.fill_between(group["size"], group["min"], group["max"], alpha=0.2)
    ax.set_xlabel("Training examples")
    ax.set_ylabel("Validation accuracy")
    ax.set_title("Learning curve (line = mean over seeds, band = min to max)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
