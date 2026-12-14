# Evaluation, Integration & Threat Monitoring Dashboard (Member 3)

This module evaluates **Frozen vs. Adaptive** phishing detection models, connects the end-to-end weekly monitoring pipeline, and visualizes results in an interactive **Streamlit** dashboard.

## Folder Structure

- `src/evaluation/metrics.py` — Calculates Accuracy, Precision, Recall, and F1-score (`calculate_metrics`).
- `src/evaluation/comparison.py` — Evaluates Frozen vs. Adaptive models on verified weekly batches (`evaluate_models`) and saves/loads history (`save_weekly_results`, `load_weekly_results`).
- `src/dashboard/components.py` — End-to-end integration orchestrator (`run_monitoring_cycle`) connecting data ingestion, `PhishingModelService`, drift detection, selective retraining, campaign clustering, and evaluation persistence.
- `src/dashboard/app.py` — Main Streamlit entry point with sidebar navigation and monitoring controls.
- `src/dashboard/pages/overview.py` — **Page 1:** KPI cards and filterable recent URL scan results.
- `src/dashboard/pages/model_monitoring.py` — **Page 2:** Frozen vs. Adaptive comparison charts, drift timeline, and retraining event history.
- `src/dashboard/pages/campaigns.py` — **Page 3:** Phishing campaign cluster breakdown and novelty alerts.
- `tests/test_evaluation.py` — Unit tests for metrics, verified-label filtering, and JSON persistence.

## How to Run Locally

1. Install dependencies:
   ```bash
   pip install streamlit pandas numpy scikit-learn plotly pytest
