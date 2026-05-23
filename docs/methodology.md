# Methodology

## Research objective

The objective is to test whether lightweight telemetry from cloud-native enterprise analytics workflows can predict near-term latency risk. The prototype focuses on one binary classification task: whether a workflow execution is likely to exceed a latency-risk threshold.

## Dataset design

The project uses synthetic data because private enterprise telemetry is often unavailable, sensitive, or difficult to share. The synthetic dataset is designed to reflect plausible workflow-level factors:

- `data_volume_gb`: size of data processed by the workflow.
- `transformation_steps`: number of transformation stages.
- `dependency_count`: number of upstream or downstream dependencies.
- `low_code_blocks`: number of low-code automation blocks.
- `queue_pressure`: normalized queue pressure from 0 to 1.
- `compute_units`: compute resources assigned to the workflow.
- `retry_count`: number of retries during execution.
- `external_api_calls`: number of external service calls.
- `latency_risk`: binary target variable.

The target is generated using a transparent latent-risk function. Larger data volume, more transformations, more dependencies, high queue pressure, and retries increase the probability of latency risk. More compute resources reduce risk. Controlled noise is added so that the task is not perfectly separable.

## Baseline method

The baseline is logistic regression with standardized numeric features. This is a suitable first benchmark because it is fast, reproducible, and easy to interpret. It provides a clear point of comparison for evaluating whether more flexible modeling adds value.

## Improved method

The improved method is a random forest classifier trained on base features plus engineered interaction features. The interaction features represent plausible workload relationships:

- data volume multiplied by queue pressure
- dependency count multiplied by external API calls
- low-code blocks multiplied by transformation steps
- retry count multiplied by queue pressure
- compute units per transformation step

This model remains lightweight while allowing nonlinear decision boundaries.

## Evaluation

The models are compared using:

- Accuracy
- Precision
- Recall
- F1 score
- ROC-AUC
- Confusion matrices

Recall and F1 are useful because missed high-risk workflows may be operationally important. ROC-AUC provides a threshold-independent comparison of ranking quality.

## Reproducibility

The experiment uses fixed random seeds for data generation, train/test splitting, and model training. Running the command below should reproduce the same structure of results:

```bash
python experiments/run_experiment.py
```

## Interpretation

The prototype should be interpreted as a controlled technical demonstration. It can show whether the improved model captures the synthetic risk mechanism better than the baseline. It does not prove that the same model would work on real enterprise telemetry.
