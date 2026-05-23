"""Improved model for latency-risk prediction."""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier


def build_improved_model(random_state: int = 42) -> RandomForestClassifier:
    """Build an interaction-aware random forest classifier.

    The improved model is still lightweight, but can learn nonlinear patterns
    across engineered features such as queue pressure and workload size.
    """
    return RandomForestClassifier(
        n_estimators=180,
        max_depth=8,
        min_samples_leaf=8,
        random_state=random_state,
        class_weight="balanced_subsample",
        n_jobs=-1,
    )
