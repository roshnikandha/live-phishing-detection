
# Drift Detection and Adaptive Retraining

## Overview

This module monitors changes in the behaviour of a
machine learning-based phishing detection model and
requests selective retraining when sustained drift
is detected.

The objective is to support adaptation to emerging
phishing patterns without retraining the entire
model from scratch.

## Module Structure

| File | Description |
|---|---|
| config.py | Configuration parameters |
| latent_monitor.py | Latent-space deviation monitoring |
| confidence_monitor.py | Confidence variation monitoring |
| drift_detector.py | Combined drift detection |
| adaptive_retrainer.py | Retraining and rollback controller |

## Features

- Reference baseline generation
- Standardized latent centroid deviation
- Confidence mean and standard deviation monitoring
- Weighted combined drift score
- Sustained drift detection
- Duplicate retraining request prevention
- Framework-independent model adapter
- Pre-retraining and post-retraining evaluation
- Model rollback mechanism
- Drift and retraining history tracking

## Architecture

```mermaid
flowchart TD
    A[ML Model Outputs] --> B[Latent Monitor]
    A --> C[Confidence Monitor]
    B --> D[Combined Drift Score]
    C --> D
    D --> E{Threshold Exceeded?}
    E -->|No| F[Reset Drift Counter]
    E -->|Yes| G[Increment Drift Counter]
    G --> H{Sustained Drift?}
    H -->|No| I[Continue Monitoring]
    H -->|Yes| J[Request Selective Retraining]
    J --> K[Backup Model State]
    K --> L[Selective Fine-Tuning]
    L --> M[Validate Updated Model]
    M -->|Accepted| N[Refresh Baseline]
    M -->|Rejected| O[Rollback Model]
```

## Configuration

| Parameter | Default |
|---|---|
| Window size | 100 |
| Latent weight | 0.6 |
| Confidence weight | 0.4 |
| Drift threshold | 0.5 |
| Sustained drift windows | 3 |
| Retraining epochs | 5 |
| Learning rate | 0.0001 |
| Batch size | 32 |

These values are provisional and require calibration
using real model outputs.

## Drift Detection Methodology

### Latent-Space Deviation

The reference mean and standard deviation are
calculated for each latent dimension.

The current centroid is compared with the reference
centroid using standardized root mean squared
distance.

The distance is normalized using:

D_latent = distance / (1 + distance)

### Confidence Variation

Changes in the mean and standard deviation of
prediction confidence are monitored.

D_confidence = (mean_difference + std_difference) / 1.5

### Combined Drift Score

D = 0.6 * D_latent + 0.4 * D_confidence

Retraining is requested when the drift score exceeds
the threshold for three consecutive monitoring
windows.

## Adaptive Retraining

The retraining controller requires a model adapter
implementing the following methods:

- save_state()
- restore_state(state)
- evaluate(validation_data)
- selective_fine_tune(training_data, epochs,
  learning_rate, batch_size)

The controller saves the original model state,
evaluates performance, requests selective fine-tuning
and evaluates the updated model.

If performance deteriorates beyond the configured
tolerance, the original model state is restored.

## Testing

Install development dependencies:

    python -m pip install -r requirements-dev.txt

Run the module tests from the repository root:

    python -m pytest tests/test_latent_monitor.py tests/test_confidence_monitor.py tests/test_drift_detector.py tests/test_adaptive_retrainer.py tests/test_drift_pipeline.py -v

### Test Coverage by Component

| Component | Tests |
|---|---:|
| Latent monitor | 6 |
| Confidence monitor | 9 |
| Drift detector | 10 |
| Adaptive retrainer | 10 |
| Pipeline simulation | 3 |
| Total | 38 |

All 38 standalone tests passed during development.

## Current Limitations

- Testing currently uses synthetic latent vectors,
  confidence scores and mock model behaviour.
- Actual neural network integration is pending.
- Selective layer freezing must be implemented in
  the real model adapter.
- Drift thresholds require empirical calibration.
- Centroid monitoring may miss distribution changes
  that do not affect the mean.
- Confidence changes do not necessarily indicate
  classification performance degradation.
- Monitoring history is currently stored in memory.
- Concurrent retraining and persistent checkpoint
  management require further implementation.

## Future Integration

The ML model must expose:

1. Fused latent representations.
2. Prediction confidence scores.
3. Selective fine-tuning functionality.
4. Model checkpoint and restoration functionality.
5. Validation performance metrics.

Verified labelled data and independent validation
datasets are required before real model updates
can be accepted.
