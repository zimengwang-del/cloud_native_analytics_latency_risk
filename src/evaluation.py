"""Evaluation utilities for comparing baseline and improved models."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_classifier(model, X_test: pd.DataFrame, y_test: pd.Series, model_name: str) -> Dict[str, float | str]:
    """Evaluate a classifier with standard binary classification metrics."""
    y_pred = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        risk_score = model.predict_proba(X_test)[:, 1]
    else:
        risk_score = y_pred

    return {
        "model": model_name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, risk_score)),
    }


def confusion_matrix_frame(y_true: pd.Series, y_pred: np.ndarray) -> pd.DataFrame:
    """Return a labeled confusion-matrix DataFrame."""
    matrix = confusion_matrix(y_true, y_pred)
    return pd.DataFrame(
        matrix,
        index=["actual_no_risk", "actual_risk"],
        columns=["predicted_no_risk", "predicted_risk"],
    )
