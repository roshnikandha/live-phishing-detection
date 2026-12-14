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
from src.dashboard.components import (
    get_strictly_verified_records,
    run_monitoring_cycle,
)


class _DummyModel:
    def __init__(self, fixed_preds, is_demo=True):
        self.fixed_preds = fixed_preds
        self.is_demo = is_demo
        self.finetune_batches = []

    def predict(self, urls, features):
        return self.fixed_preds[: len(urls)]

    def predict_with_details(self, urls, features):
        preds = self.predict(urls, features)
        results = []
        for idx, url in enumerate(urls):
            feat = np.asarray(features[idx], dtype=float)
            results.append({
                "url": url,
                "prediction": preds[idx],
                "confidence": 0.90 if idx % 2 == 0 else 0.55,
                "fused_embedding": feat.tolist(),
            })
        return results

    def selective_finetune(self, verified_batch):
        self.finetune_batches.append(verified_batch.copy())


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


def test_calculate_metrics_rejects_benign_candidate_and_unverified_labels():
    for bad_label in ["benign_candidate", "phishing_candidate", "candidate", "unverified", None]:
        with pytest.raises(ValueError):
            calculate_metrics([bad_label, "phishing"], [0, 1])


def test_evaluate_models_filters_unverified_and_missing_flag_rows():
    missing_flag_batch = pd.DataFrame([
        {"url": "http://bad1.xyz", "source": "PhishTank", "first_seen": "2026-12-01", "label": "phishing", "features": [0.9, 0.8]},
        {"url": "https://good1.org", "source": "Tranco", "first_seen": "2026-12-01", "label": "legitimate", "features": [0.1, 0.2]},
    ])
    frozen = _DummyModel(["legitimate", "legitimate"])
    adaptive = _DummyModel(["phishing", "legitimate"])
    empty_report = evaluate_models(frozen, adaptive, missing_flag_batch)
    assert empty_report["evaluated_samples"] == 0

    batch = pd.DataFrame([
        {"url": "http://bad1.xyz", "source": "PhishTank", "first_seen": "2026-12-01", "label": "phishing", "label_verified": True, "features": [0.9, 0.8]},
        {"url": "https://good1.org", "source": "Tranco", "first_seen": "2026-12-01", "label": "legitimate", "label_verified": True, "features": [0.1, 0.2]},
        {"url": "https://candidate.org", "source": "Tranco", "first_seen": "2026-12-01", "label": "benign_candidate", "label_verified": False, "features": [0.2, 0.2]},
        {"url": "https://string-flag.org", "source": "Tranco", "first_seen": "2026-12-01", "label": "legitimate", "label_verified": "True", "features": [0.2, 0.2]},
    ])

    report = evaluate_models(frozen, adaptive, batch)
    assert report["evaluated_samples"] == 2
    assert report["frozen_metrics"]["accuracy"] == 0.5
    assert report["adaptive_metrics"]["accuracy"] == 1.0


def test_retraining_gate_and_disjoint_evaluation(tmp_path):
    unverified_batch = pd.DataFrame([
        {"url": f"https://tranco-{i}.org", "source": "Tranco", "first_seen": "2026-12-01", "label": "benign_candidate", "label_verified": False, "features": [0.9, 0.9]}
        for i in range(4)
    ])
    assert get_strictly_verified_records(unverified_batch).empty

    frozen = _DummyModel(["phishing"] * 10, is_demo=True)
    adaptive = _DummyModel(["phishing"] * 10, is_demo=True)

    res1 = run_monitoring_cycle(
        weekly_batch=unverified_batch,
        week_id="Week 1",
        frozen_model=frozen,
        adaptive_model=adaptive,
        is_demo=True,
        drift_threshold=0.01,
        consecutive_windows=1,
        storage_dir=tmp_path,
    )
    assert res1["drift"]["baseline_initialized"] is True
    assert res1["drift"]["baseline_source"] == "demo_synthetic_batch"
    assert res1["drift"]["retraining_triggered"] is False
    assert len(adaptive.finetune_batches) == 0

    verified_batch = pd.DataFrame([
        {"url": f"http://phish-{i}.xyz", "source": "PhishTank", "first_seen": "2026-12-08", "label": "phishing", "label_verified": True, "features": [5.0, 5.0]}
        for i in range(3)
    ] + [
        {"url": f"https://legit-{i}.org", "source": "Tranco", "first_seen": "2026-12-08", "label": "legitimate", "label_verified": True, "features": [4.5, 4.5]}
        for i in range(3)
    ])

    res2 = run_monitoring_cycle(
        weekly_batch=verified_batch,
        week_id="Week 2",
        frozen_model=frozen,
        adaptive_model=adaptive,
        is_demo=True,
        drift_threshold=0.01,
        consecutive_windows=1,
        storage_dir=tmp_path,
    )
    assert res2["drift"]["retraining_triggered"] is True
    assert res2["evaluation"]["train_eval_disjoint"] is True
    assert res2["evaluation"]["evaluation_split"] == "held_out_split"
    assert len(adaptive.finetune_batches) == 1
    assert len(adaptive.finetune_batches[0]) + res2["evaluation"]["evaluated_samples"] == 6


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