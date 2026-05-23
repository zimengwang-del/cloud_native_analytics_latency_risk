"""Baseline model for latency-risk prediction."""

from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_baseline_model(random_state: int = 42) -> Pipeline:
    """Build a logistic regression baseline pipeline.

    Logistic regression is used because it is fast, simple, and interpretable.
    """
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    random_state=random_state,
                ),
            ),
        ]
    )
