"""
Member 3 — Task 1: Evaluation Metrics
Calculates accuracy, precision, recall, and F1-score for phishing URL predictions.
"""

import math
import numbers
from typing import Iterable, Dict, List
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

PHISHING_LABELS = {"phishing", "malicious", "1", "true", "bad"}
LEGITIMATE_LABELS = {"legitimate", "benign", "safe", "0", "false", "good"}
CANDIDATE_LABELS = {
    "benign_candidate",
    "phishing_candidate",
    "candidate",
    "unverified",
    "unknown",
}


def _normalize_labels(labels: Iterable) -> List[int]:
    """
    Convert verified string/bool/int labels into binary integers (1 = phishing, 0 = legitimate).
    Candidate or unverified labels (such as 'benign_candidate') are explicitly rejected.
    """
    normalized: List[int] = []
    for val in labels:
        if val is None:
            raise ValueError("Missing (None) label value cannot be normalized.")

        if isinstance(val, bool) or type(val).__name__ == "bool_":
            normalized.append(1 if bool(val) else 0)
        elif isinstance(val, str):
            cleaned = val.strip().lower()
            if cleaned in CANDIDATE_LABELS:
                raise ValueError(
                    f"Candidate or unverified label {val!r} cannot be normalized as legitimate or phishing."
                )
            if cleaned in PHISHING_LABELS:
                normalized.append(1)
            elif cleaned in LEGITIMATE_LABELS:
                normalized.append(0)
            else:
                raise ValueError(f"Unrecognized label value: {val!r}")
        elif isinstance(val, numbers.Real):
            float_val = float(val)
            if math.isnan(float_val):
                raise ValueError("NaN label value cannot be normalized.")
            int_val = int(float_val)
            if int_val != float_val or int_val not in {0, 1}:
                raise ValueError(f"Unrecognized numeric label value: {val!r}; expected 0 or 1.")
            normalized.append(int_val)
        else:
            raise ValueError(f"Unsupported label type ({type(val).__name__}): {val!r}")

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
