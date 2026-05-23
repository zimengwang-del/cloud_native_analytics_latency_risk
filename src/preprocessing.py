"""Preprocessing utilities for the latency-risk experiment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split


TARGET_COLUMN = "latency_risk"

BASE_FEATURES: List[str] = [
    "data_volume_gb",
    "transformation_steps",
    "dependency_count",
    "low_code_blocks",
    "queue_pressure",
    "compute_units",
    "retry_count",
    "external_api_calls",
]

ENGINEERED_FEATURES: List[str] = [
    "volume_x_queue",
    "dependency_x_api_calls",
    "low_code_x_steps",
    "retry_x_queue",
    "compute_per_step",
]


@dataclass(frozen=True)
class SplitData:
    """Container for train/test splits."""

    X_train_base: pd.DataFrame
    X_test_base: pd.DataFrame
    X_train_full: pd.DataFrame
    X_test_full: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add interaction features that represent orchestration complexity."""
    out = df.copy()
    out["volume_x_queue"] = out["data_volume_gb"] * out["queue_pressure"]
    out["dependency_x_api_calls"] = out["dependency_count"] * out["external_api_calls"]
    out["low_code_x_steps"] = out["low_code_blocks"] * out["transformation_steps"]
    out["retry_x_queue"] = out["retry_count"] * out["queue_pressure"]
    out["compute_per_step"] = out["compute_units"] / (out["transformation_steps"] + 1.0)
    return out


def make_train_test_split(
    df: pd.DataFrame,
    test_size: float = 0.25,
    random_state: int = 42,
) -> SplitData:
    """Create reproducible train/test splits for base and full feature sets."""
    prepared = add_engineered_features(df)

    X_base = prepared[BASE_FEATURES]
    X_full = prepared[BASE_FEATURES + ENGINEERED_FEATURES]
    y = prepared[TARGET_COLUMN]

    X_train_base, X_test_base, y_train, y_test = train_test_split(
        X_base,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    X_train_full = X_full.loc[X_train_base.index]
    X_test_full = X_full.loc[X_test_base.index]

    return SplitData(
        X_train_base=X_train_base,
        X_test_base=X_test_base,
        X_train_full=X_train_full,
        X_test_full=X_test_full,
        y_train=y_train,
        y_test=y_test,
    )
