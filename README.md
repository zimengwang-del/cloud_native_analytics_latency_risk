# Cloud-Native Analytics Latency Risk Prototype

## Project overview

This repository is a small, reproducible research prototype for predicting whether an enterprise analytics workflow is at risk of missing a near-term service-level latency target. The prototype uses synthetic but realistic telemetry for cloud-native data pipelines, including workload size, task parallelism, queue pressure, retry count, dependency count, and low-code automation complexity.

The project is intentionally narrow. It does not claim to be a production monitoring platform. It is designed to show how an applied research idea in enterprise analytics, low-code automation, and cloud-native data architecture can be translated into a clear technical implementation.

## Research problem

**Can lightweight workload and orchestration signals predict whether a cloud-native enterprise analytics job will exceed a latency threshold, and can an interaction-aware model improve over a simple baseline?**

The task is a binary classification problem:

- **Input:** synthetic telemetry describing one analytics workflow execution.
- **Output:** whether the workflow is likely to exceed the latency-risk threshold.
- **Baseline method:** logistic regression using standardized numeric features.
- **Improved method:** random forest using engineered interaction features that capture relationships among data volume, orchestration complexity, queue pressure, and retries.

## Why the topic matters

Enterprise analytics systems increasingly combine cloud-native data infrastructure, automated workflows, and low-code components. These systems can make analytics faster to deploy, but they may also introduce hidden performance risk when workflows become larger, more dependent on external services, or more sensitive to queue pressure. A lightweight risk model can help researchers study which factors are associated with latency risk before building more complex systems.

## Repository structure

```text
cloud_native_analytics_latency_risk/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    data_generator.py
    preprocessing.py
    baseline.py
    model.py
    evaluation.py
    visualization.py
  experiments/
    run_experiment.py
  docs/
    methodology.md
    limitations.md
    research_positioning.md
  tests/
    test_basic.py
```

## Installation

Create and activate a Python environment, then install the dependencies:

```bash
pip install -r requirements.txt
```

The project uses only lightweight libraries:

- pandas
- numpy
- scikit-learn
- matplotlib

## Quick start

Run the full reproducible experiment from the repository root:

```bash
python experiments/run_experiment.py
```

This command will:

1. Generate a synthetic cloud-native analytics telemetry dataset.
2. Preprocess the data and create interaction features.
3. Train a baseline logistic regression model.
4. Train an improved random forest model.
5. Evaluate both models.
6. Save outputs to the `outputs/` directory.

## Methodology summary

The synthetic data generator creates workflow-level observations for enterprise analytics jobs. Each observation includes operational variables such as data volume, transformation steps, dependency count, retry count, queue pressure, compute allocation, and low-code automation complexity. The target variable is generated from a transparent risk mechanism with controlled noise.

The baseline model uses logistic regression because it is simple, interpretable, and appropriate for a first benchmark. The improved model uses a random forest with additional engineered interaction features, because latency risk often depends on nonlinear combinations of workload size, dependency structure, and orchestration pressure.

Evaluation uses accuracy, precision, recall, F1 score, ROC-AUC, and a confusion matrix. The experiment uses a fixed random seed to support reproducibility.

## Example output

After running the experiment, the console will print a table similar to:

```text
model                 accuracy  precision  recall   f1   roc_auc
Baseline Logistic     0.77      0.67       0.38    0.49  0.78
Improved RandomForest 0.73      0.53       0.56    0.55  0.77 0.88      0.84       0.83    0.84  0.93
```

Exact values may vary slightly by environment, but the fixed seed should keep results stable.

The experiment also creates:

```text
outputs/
  metrics.csv
  confusion_matrix_baseline.png
  confusion_matrix_improved.png
  feature_importance.png
  synthetic_analytics_workflows.csv
```

## Limitations

This project uses synthetic data and should not be interpreted as validated evidence about real enterprise systems. It is a research prototype for demonstrating a reproducible modeling workflow. Real deployment would require historical telemetry, stronger validation, monitoring for data drift, and review by system owners.

See `docs/limitations.md` for more detail.

## Future work

Future extensions could include:

- Validation on public or organization-approved telemetry.
- Time-aware evaluation using rolling train/test splits.
- Model calibration for more reliable risk scores.
- Cost-sensitive thresholds for different operational priorities.
- Lightweight explainability reports for workflow owners.

## Disclaimer

This repository is a research prototype. It is not a production reliability system, not a commercial platform, and not a claim of real-world operational impact.
