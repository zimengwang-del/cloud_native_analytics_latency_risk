# Limitations and Future Work

## Limitations

1. **Synthetic data only**  
   The dataset is generated from a designed mechanism. It does not represent measured logs from a real enterprise analytics platform.

2. **Simplified workflow representation**  
   Real cloud-native analytics workflows include scheduling policies, storage systems, network conditions, data skew, and service-specific behavior that are not fully represented here.

3. **No temporal validation**  
   The experiment uses a random train/test split. Real operational systems should be evaluated with time-based splits to test generalization across changing workloads.

4. **Limited model scope**  
   The improved model is a random forest. It is useful for a lightweight prototype, but it is not necessarily optimal for real telemetry.

5. **No production monitoring**  
   The repository does not include model deployment, alert routing, data drift monitoring, access control, or incident response workflows.

## Future work

- Evaluate with approved real or public workflow telemetry.
- Add time-aware validation with rolling windows.
- Calibrate predicted risk scores.
- Compare cost-sensitive thresholds for different operational priorities.
- Add lightweight model explanation reports for workflow maintainers.
- Extend the data generator to simulate scheduling policies and resource contention.
