"""
Member 3 — Task 5: Unit Tests for Evaluation Metrics, Model Comparison, and Persistence
Run with: pytest tests/test_evaluation.py -v
"""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import calculate_metrics
from src.evaluation.comparison import (
    evaluate_models,
    save_weekly_results,
    load_weekly_results,
)


class _DummyModel:
    def __init__(self, fixed_preds):
        self.fixed_preds = fixed_preds

    def predict(self, urls, features):
        return self.fixed_preds[: len(urls)]


def test_calculate_metrics_perfect_and_mixed():
    y_true = [1, 0, 1, 0]
    y_pred = [1, 0, 1, 0]
    res = calculate_metrics(y_true, y_pred)
    assert res == {
        "accuracy": 1.0,
        "precision": 1.0,
        "recall": 1.0,
        "f1_score": 1.0,
    }

    # String labels & partial errors
    y_true_str = ["phishing", "legitimate", "phishing", "legitimate"]
    y_pred_str = ["phishing", "phishing", "legitimate", "legitimate"]
    mixed = calculate_metrics(y_true_str, y_pred_str)
    assert mixed["accuracy"] == 0.5
    assert mixed["precision"] == 0.5
    assert mixed["recall"] == 0.5
    assert mixed["f1_score"] == 0.5


def test_calculate_metrics_empty_and_mismatch():
    assert calculate_metrics([], []) == {
        "accuracy": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "f1_score": 0.0,
    }
    with pytest.raises(ValueError):
        calculate_metrics([1, 0], [1])


def test_evaluate_models_filters_unverified_rows():
    batch = pd.DataFrame([
        {"url": "http://bad1.xyz", "source": "PhishTank", "first_seen": "2026-12-01", "label": "phishing", "label_verified": True, "features": [0.9, 0.8]},
        {"url": "https://good1.org", "source": "Tranco", "first_seen": "2026-12-01", "label": "legitimate", "label_verified": True, "features": [0.1, 0.2]},
        {"url": "https://unverified.org", "source": "Tranco", "first_seen": "2026-12-01", "label": None, "label_verified": False, "features": [0.2, 0.2]},
    ])

    frozen = _DummyModel(["legitimate", "legitimate"])  # misses phishing
    adaptive = _DummyModel(["phishing", "legitimate"])  # gets both right

    report = evaluate_models(frozen, adaptive, batch)
    assert report["evaluated_samples"] == 2
    assert report["frozen_metrics"]["accuracy"] == 0.5
    assert report["adaptive_metrics"]["accuracy"] == 1.0


def test_save_and_load_weekly_results(tmp_path):
    storage = tmp_path / "weekly_results.json"
    f_metrics = {"accuracy": 0.75, "precision": 0.80, "recall": 0.70, "f1_score": 0.7467}
    a_metrics = {"accuracy": 0.92, "precision": 0.94, "recall": 0.90, "f1_score": 0.9196}

    save_weekly_results(
        week_id="Week 1",
        frozen_metrics=f_metrics,
        adaptive_metrics=a_metrics,
        drift_score=0.3125,
        retraining_triggered=True,
        storage_path=storage,
    )

    loaded = load_weekly_results(storage)
    assert len(loaded) == 1
    assert loaded[0]["week_id"] == "Week 1"
    assert loaded[0]["drift_score"] == 0.3125
    assert loaded[0]["retraining_triggered"] is True
    assert loaded[0]["adaptive_metrics"]["accuracy"] == 0.92
