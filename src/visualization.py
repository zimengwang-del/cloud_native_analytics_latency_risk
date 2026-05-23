"""Visualization utilities for experiment outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix


def plot_confusion_matrix(y_true, y_pred, title: str, output_path: str | Path) -> None:
    """Save a confusion matrix plot."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    matrix = confusion_matrix(y_true, y_pred)
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["No risk", "Latency risk"],
    )
    display.plot(values_format="d")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_feature_importance(
    feature_names: Sequence[str],
    importances: np.ndarray,
    output_path: str | Path,
    top_n: int = 10,
) -> None:
    """Save a horizontal bar chart for top feature importances."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    importance_df = (
        pd.DataFrame({"feature": list(feature_names), "importance": importances})
        .sort_values("importance", ascending=False)
        .head(top_n)
        .sort_values("importance", ascending=True)
    )

    plt.figure(figsize=(8, 5))
    plt.barh(importance_df["feature"], importance_df["importance"])
    plt.xlabel("Importance")
    plt.title("Top feature importances: improved model")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
