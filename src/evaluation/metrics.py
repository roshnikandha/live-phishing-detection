"""
Member 3 — Task 1: Evaluation Metrics
Calculates accuracy, precision, recall, and F1-score for phishing URL predictions.
"""

from typing import Iterable, Dict, List
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def _normalize_labels(labels: Iterable) -> List[int]:
    """Convert string/bool/int labels into binary integers (1 = phishing, 0 = legitimate)."""
    normalized = []
    for val in labels:
        if isinstance(val, str):
            cleaned = val.strip().lower()
            if cleaned in {"phishing", "malicious", "1", "true", "bad"}:
                normalized.append(1)
            elif cleaned in {"legitimate", "benign", "safe", "0", "false", "good"}:
                normalized.append(0)
            else:
                raise ValueError(f"Unrecognized label value: {val!r}")
        elif isinstance(val, bool):
            normalized.append(1 if val else 0)
        else:
            normalized.append(int(val))
    return normalized


def calculate_metrics(y_true, y_pred) -> Dict[str, float]:
    """
    Calculate accuracy, precision, recall, and F1-score.

    Parameters
    ----------
    y_true : array-like
        Ground-truth labels (1/'phishing' or 0/'legitimate').
    y_pred : array-like
        Model predicted labels (1/'phishing' or 0/'legitimate').

    Returns
    -------
    dict
        Dictionary with keys: 'accuracy', 'precision', 'recall', 'f1_score'.
    """
    y_true_bin = _normalize_labels(y_true)
    y_pred_bin = _normalize_labels(y_pred)

    if len(y_true_bin) == 0:
        return {
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1_score": 0.0,
        }

    if len(y_true_bin) != len(y_pred_bin):
        raise ValueError(
            f"Length mismatch: y_true has {len(y_true_bin)} items, "
            f"y_pred has {len(y_pred_bin)} items."
        )

    return {
        "accuracy": round(float(accuracy_score(y_true_bin, y_pred_bin)), 4),
        "precision": round(float(precision_score(y_true_bin, y_pred_bin, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_bin, y_pred_bin, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true_bin, y_pred_bin, zero_division=0)), 4),
    }
