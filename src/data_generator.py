"""Synthetic data generation for cloud-native enterprise analytics workflows.

The generator intentionally uses a transparent mechanism. It creates a dataset
that resembles workflow telemetry without using private or proprietary logs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Return the logistic sigmoid transformation."""
    return 1.0 / (1.0 + np.exp(-x))


def generate_synthetic_workflows(
    n_samples: int = 3000,
    random_state: int = 42,
    output_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Generate synthetic workflow-level telemetry.

    Parameters
    ----------
    n_samples:
        Number of workflow executions to simulate.
    random_state:
        Seed used for reproducible generation.
    output_path:
        Optional CSV path. If provided, the generated data is saved.

    Returns
    -------
    pandas.DataFrame
        Synthetic telemetry with a binary latency-risk target.
    """
    rng = np.random.default_rng(random_state)

    data_volume_gb = rng.lognormal(mean=2.3, sigma=0.75, size=n_samples)
    transformation_steps = rng.poisson(lam=9, size=n_samples) + 1
    dependency_count = rng.poisson(lam=4, size=n_samples)
    low_code_blocks = rng.poisson(lam=7, size=n_samples) + 1
    queue_pressure = rng.beta(a=2.2, b=4.0, size=n_samples)
    compute_units = rng.choice([2, 4, 8, 16], size=n_samples, p=[0.20, 0.35, 0.30, 0.15])
    retry_count = rng.poisson(lam=0.5 + 1.4 * queue_pressure, size=n_samples)
    external_api_calls = rng.poisson(lam=2.0 + dependency_count * 0.4, size=n_samples)

    # Transparent latent risk process. This reflects plausible mechanisms:
    # large data, more dependencies, queue pressure, retries, and complex
    # low-code automation increase risk, while more compute reduces it.
    nonlinear_pressure = (
        0.020 * data_volume_gb * queue_pressure
        + 0.030 * dependency_count * external_api_calls
        + 0.010 * low_code_blocks * transformation_steps
        + 0.50 * retry_count * queue_pressure
        + 0.55 * (queue_pressure > 0.65)
        + 0.45 * ((data_volume_gb > 18) & (compute_units <= 4))
    )

    linear_risk = (
        -4.5
        + 0.030 * data_volume_gb
        + 0.050 * transformation_steps
        + 0.10 * dependency_count
        + 0.04 * low_code_blocks
        + 1.3 * queue_pressure
        + 0.22 * retry_count
        + 0.04 * external_api_calls
        - 0.11 * compute_units
        + nonlinear_pressure
    )

    probability = sigmoid(linear_risk)
    latency_risk = rng.binomial(1, probability, size=n_samples)

    # Simulated observed latency is included for analysis, but the model only
    # predicts the binary risk label.
    estimated_latency_seconds = (
        30
        + 1.7 * data_volume_gb
        + 3.5 * transformation_steps
        + 6.0 * dependency_count
        + 10.0 * queue_pressure
        + 12.0 * retry_count
        - 2.0 * compute_units
        + rng.normal(0, 12, size=n_samples)
    )
    estimated_latency_seconds = np.maximum(estimated_latency_seconds, 5)

    df = pd.DataFrame(
        {
            "data_volume_gb": data_volume_gb.round(3),
            "transformation_steps": transformation_steps,
            "dependency_count": dependency_count,
            "low_code_blocks": low_code_blocks,
            "queue_pressure": queue_pressure.round(4),
            "compute_units": compute_units,
            "retry_count": retry_count,
            "external_api_calls": external_api_calls,
            "estimated_latency_seconds": estimated_latency_seconds.round(2),
            "latency_risk": latency_risk,
        }
    )

    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)

    return df


if __name__ == "__main__":
    generate_synthetic_workflows(output_path="outputs/synthetic_analytics_workflows.csv")
    print("Synthetic dataset saved to outputs/synthetic_analytics_workflows.csv")
