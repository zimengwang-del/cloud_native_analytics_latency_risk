"""Run the full reproducible latency-risk experiment.

Run from the repository root:

    python experiments/run_experiment.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

# Keep imports consistent when the script is run from the repository root.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.baseline import build_baseline_model
from src.data_generator import generate_synthetic_workflows
from src.evaluation import evaluate_classifier
from src.model import build_improved_model
from src.preprocessing import BASE_FEATURES, ENGINEERED_FEATURES, make_train_test_split
from src.visualization import plot_confusion_matrix, plot_feature_importance


def main() -> None:
    """Execute data generation, training, evaluation, and visualization."""
    output_dir = REPO_ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    data_path = output_dir / "synthetic_analytics_workflows.csv"
    df = generate_synthetic_workflows(
        n_samples=3000,
        random_state=42,
        output_path=data_path,
    )

    split = make_train_test_split(df, test_size=0.25, random_state=42)

    baseline = build_baseline_model(random_state=42)
    baseline.fit(split.X_train_base, split.y_train)

    improved = build_improved_model(random_state=42)
    improved.fit(split.X_train_full, split.y_train)

    baseline_metrics = evaluate_classifier(
        baseline,
        split.X_test_base,
        split.y_test,
        model_name="Baseline Logistic Regression",
    )
    improved_metrics = evaluate_classifier(
        improved,
        split.X_test_full,
        split.y_test,
        model_name="Improved Random Forest",
    )

    metrics_df = pd.DataFrame([baseline_metrics, improved_metrics])
    metrics_df.to_csv(output_dir / "metrics.csv", index=False)

    print("\nEvaluation metrics")
    print(metrics_df.round(4).to_string(index=False))

    baseline_pred = baseline.predict(split.X_test_base)
    improved_pred = improved.predict(split.X_test_full)

    plot_confusion_matrix(
        split.y_test,
        baseline_pred,
        "Baseline logistic regression",
        output_dir / "confusion_matrix_baseline.png",
    )
    plot_confusion_matrix(
        split.y_test,
        improved_pred,
        "Improved random forest",
        output_dir / "confusion_matrix_improved.png",
    )

    plot_feature_importance(
        BASE_FEATURES + ENGINEERED_FEATURES,
        improved.feature_importances_,
        output_dir / "feature_importance.png",
    )

    print(f"\nSaved outputs to: {output_dir}")


if __name__ == "__main__":
    main()
