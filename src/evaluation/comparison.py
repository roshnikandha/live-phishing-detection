"""
Member 3 — Task 2: Frozen vs Adaptive Model Comparison & Persistence
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.evaluation.metrics import calculate_metrics

DEFAULT_RESULTS_PATH = Path("data/monitoring_results/weekly_results.json")


def _extract_predictions(model: Any, urls: List[str], features: Any) -> List[Any]:
    """
    Call the model's prediction interface.
    Supports PhishingModelService.predict(urls, features) and
    PhishingModelService.predict_with_details(urls, features).
    """
    if hasattr(model, "predict"):
        try:
            preds = model.predict(urls, features)
        except TypeError:
            preds = model.predict(features)
    elif hasattr(model, "predict_with_details"):
        details = model.predict_with_details(urls, features)
        preds = [item["prediction"] for item in details]
    else:
        raise TypeError("Model must implement predict(urls, features) or predict_with_details(urls, features).")

    if len(preds) > 0 and isinstance(preds[0], dict) and "prediction" in preds[0]:
        preds = [item["prediction"] for item in preds]

    return list(preds)


def _is_strictly_verified(value: Any) -> bool:
    """Return True only for an explicit boolean True flag."""
    return isinstance(value, (bool, np.bool_)) and bool(value)


def _filter_verified_batch(weekly_batch: pd.DataFrame) -> pd.DataFrame:
    """
    Keep only rows that have an explicit verified ground-truth label.
    Missing or False label_verified flags, and Tranco benign_candidate rows,
    are excluded from evaluation.
    """
    if "label" not in weekly_batch.columns:
        raise ValueError("weekly_batch must contain a 'label' column for evaluation.")

    if "label_verified" not in weekly_batch.columns:
        return weekly_batch.iloc[0:0].copy()

    labeled = weekly_batch.dropna(subset=["label"]).copy()
    if labeled.empty:
        return labeled

    is_verified = labeled["label_verified"].map(_is_strictly_verified).astype(bool)
    not_candidate = labeled["label"].map(
        lambda val: str(val).strip().lower() != "benign_candidate"
    ).astype(bool)
    return labeled[is_verified & not_candidate].copy()


def evaluate_models(
    frozen_model,
    adaptive_model,
    weekly_batch: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Evaluate both frozen and adaptive models on the same labeled weekly batch.
    """
    labeled_batch = _filter_verified_batch(weekly_batch)

    if labeled_batch.empty:
        empty_metrics = {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1_score": 0.0}
        return {
            "frozen_metrics": empty_metrics.copy(),
            "adaptive_metrics": empty_metrics.copy(),
            "evaluated_samples": 0,
            "frozen_predictions": [],
            "adaptive_predictions": [],
        }

    urls = labeled_batch["url"].tolist()
    y_true = labeled_batch["label"].tolist()

    if "features" in labeled_batch.columns:
        features = np.vstack(labeled_batch["features"].tolist())
    else:
        feature_cols = [c for c in labeled_batch.columns if c not in {"url", "source", "first_seen", "label", "label_verified"}]
        features = labeled_batch[feature_cols].to_numpy()

    frozen_preds = _extract_predictions(frozen_model, urls, features)
    adaptive_preds = _extract_predictions(adaptive_model, urls, features)

    frozen_metrics = calculate_metrics(y_true, frozen_preds)
    adaptive_metrics = calculate_metrics(y_true, adaptive_preds)

    return {
        "frozen_metrics": frozen_metrics,
        "adaptive_metrics": adaptive_metrics,
        "evaluated_samples": int(len(labeled_batch)),
        "frozen_predictions": frozen_preds,
        "adaptive_predictions": adaptive_preds,
    }


def save_weekly_results(
    week_id: str,
    frozen_metrics: Dict[str, float],
    adaptive_metrics: Dict[str, float],
    drift_score: float,
    retraining_triggered: bool,
    storage_path: Optional[Path] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    Persist weekly evaluation & drift results to JSON for dashboard visualization.
    Updates the record if week_id already exists; otherwise appends a new entry.
    """
    path = Path(storage_path) if storage_path is not None else DEFAULT_RESULTS_PATH
    path.parent.mkdir(parents=True, exist_ok=True)

    history: List[Dict[str, Any]] = []
    if path.exists():
        try:
            with path.open("r", encoding="utf-8") as f:
                history = json.load(f)
        except json.JSONDecodeError:
            history = []

    record: Dict[str, Any] = {
        "week_id": str(week_id),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "frozen_metrics": frozen_metrics,
        "adaptive_metrics": adaptive_metrics,
        "drift_score": round(float(drift_score), 4),
        "retraining_triggered": bool(retraining_triggered),
    }

    if extra_metadata:
        record.update(extra_metadata)

    updated = False
    for idx, existing in enumerate(history):
        if existing.get("week_id") == str(week_id):
            history[idx] = record
            updated = True
            break

    if not updated:
        history.append(record)

    with path.open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    return path


def load_weekly_results(storage_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Load persisted weekly monitoring results for the dashboard."""
    path = Path(storage_path) if storage_path is not None else DEFAULT_RESULTS_PATH
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)