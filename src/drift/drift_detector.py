
import numpy as np

from .latent_monitor import LatentMonitor
from .confidence_monitor import ConfidenceMonitor

from .config import (
    LATENT_WEIGHT,
    CONFIDENCE_WEIGHT,
    DRIFT_THRESHOLD,
    SUSTAINED_DRIFT_WINDOWS,
    WINDOW_SIZE,
)


class DriftDetector:
    """Detect sustained drift using model outputs."""

    def __init__(self):
        self.latent_monitor = LatentMonitor()
        self.confidence_monitor = ConfidenceMonitor()

        self.threshold = DRIFT_THRESHOLD
        self.required_windows = SUSTAINED_DRIFT_WINDOWS

        self.drift_counter = 0
        self.history = []

        self.is_fitted = False
        self.retraining_pending = False

    def fit(self, reference_vectors, reference_confidences):
        """Establish the reference model behaviour."""

        vectors = self.latent_monitor._validate_vectors(
            reference_vectors
        )

        confidences = (
            self.confidence_monitor._validate_confidences(
                reference_confidences
            )
        )

        if len(vectors) != len(confidences):
            raise ValueError(
                "Reference vectors and confidence scores "
                "must have the same number of samples."
            )

        self.latent_monitor.fit(vectors)
        self.confidence_monitor.fit(confidences)

        self.drift_counter = 0
        self.retraining_pending = False
        self.is_fitted = True

    def detect(self, current_vectors, current_confidences):
        """Evaluate drift for one monitoring window."""

        if not self.is_fitted:
            raise RuntimeError(
                "Fit the reference distribution first."
            )

        vectors = self.latent_monitor._validate_vectors(
            current_vectors
        )

        confidences = (
            self.confidence_monitor._validate_confidences(
                current_confidences
            )
        )

        if len(vectors) != len(confidences):
            raise ValueError(
                "Latent vectors and confidence scores "
                "must have the same number of samples."
            )

        if len(vectors) != WINDOW_SIZE:
            raise ValueError(
                f"Expected exactly {WINDOW_SIZE} samples "
                "in each monitoring window."
            )

        # Calculate individual drift scores
        latent_score = (
            self.latent_monitor.calculate_deviation(
                vectors
            )
        )

        confidence_score = (
            self.confidence_monitor.calculate_deviation(
                confidences
            )
        )

        # Calculate combined drift score
        drift_score = (
            LATENT_WEIGHT * latent_score
            + CONFIDENCE_WEIGHT * confidence_score
        )

        drift_detected = drift_score > self.threshold

        # Monitor consecutive abnormal windows
        if drift_detected:
            self.drift_counter += 1
        else:
            self.drift_counter = 0

        sustained_drift = (
            self.drift_counter >= self.required_windows
        )

        # Avoid duplicate retraining requests
        trigger_retraining = (
            sustained_drift
            and not self.retraining_pending
        )

        if trigger_retraining:
            self.retraining_pending = True

        result = {
            "latent_score": float(latent_score),
            "confidence_score": float(confidence_score),
            "drift_score": float(drift_score),
            "drift_detected": drift_detected,
            "consecutive_drift_windows": self.drift_counter,
            "sustained_drift": sustained_drift,
            "trigger_retraining": trigger_retraining,
            "retraining_pending": self.retraining_pending,
        }

        self.history.append(result.copy())

        return result

    def reset(self):
        """Reset detection state after retraining resolution."""

        self.drift_counter = 0
        self.retraining_pending = False

    def get_history(self):
        """Return previously recorded drift results."""

        return [result.copy() for result in self.history]
