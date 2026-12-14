
import numpy as np


class ConfidenceMonitor:
    """Monitor changes in model prediction confidence."""

    def __init__(self):
        self.reference_mean = None
        self.reference_std = None

    @staticmethod
    def _validate_confidences(confidences):
        confidences = np.asarray(
            confidences, dtype=float
        )

        if confidences.ndim != 1 or confidences.size == 0:
            raise ValueError(
                "Expected a non-empty 1D array "
                "of confidence scores."
            )

        if not np.all(np.isfinite(confidences)):
            raise ValueError(
                "Confidence scores must be finite."
            )

        if np.any(confidences < 0) or np.any(
            confidences > 1
        ):
            raise ValueError(
                "Confidence scores must be between 0 and 1."
            )

        return confidences

    def fit(self, reference_confidences):
        """Establish the reference confidence distribution."""

        reference_confidences = (
            self._validate_confidences(
                reference_confidences
            )
        )

        self.reference_mean = float(
            np.mean(reference_confidences)
        )

        self.reference_std = float(
            np.std(reference_confidences)
        )

    def calculate_deviation(self, current_confidences):
        """Calculate the normalized confidence drift score."""

        if self.reference_mean is None or self.reference_std is None:
            raise RuntimeError(
                "Fit the reference distribution first."
            )

        current_confidences = (
            self._validate_confidences(
                current_confidences
            )
        )

        current_mean = np.mean(current_confidences)
        current_std = np.std(current_confidences)

        mean_deviation = abs(
            current_mean - self.reference_mean
        )

        std_deviation = abs(
            current_std - self.reference_std
        )

        drift_score = (
            mean_deviation + std_deviation
        ) / 1.5

        return float(np.clip(drift_score, 0, 1))
