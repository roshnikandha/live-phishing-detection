
import numpy as np

from .config import EPSILON


class LatentMonitor:
    """Monitor changes in the model's latent representations."""

    def __init__(self):
        self.reference_mean = None
        self.reference_std = None

    @staticmethod
    def _validate_vectors(vectors):
        vectors = np.asarray(vectors, dtype=float)

        if vectors.ndim != 2 or 0 in vectors.shape:
            raise ValueError(
                "Expected a non-empty 2D array of latent vectors."
            )

        if not np.all(np.isfinite(vectors)):
            raise ValueError(
                "Latent vectors must contain finite values."
            )

        return vectors

    def fit(self, reference_vectors):
        """Establish the reference latent distribution."""

        reference_vectors = self._validate_vectors(
            reference_vectors
        )

        self.reference_mean = np.mean(
            reference_vectors, axis=0
        )

        self.reference_std = np.std(
            reference_vectors, axis=0
        )

        self.reference_std = np.maximum(
            self.reference_std, EPSILON
        )

    def calculate_deviation(self, current_vectors):
        """Calculate the normalized latent drift score."""

        if self.reference_mean is None:
            raise RuntimeError(
                "Fit the reference distribution first."
            )

        current_vectors = self._validate_vectors(
            current_vectors
        )

        if current_vectors.shape[1] != len(
            self.reference_mean
        ):
            raise ValueError(
                "Latent vector dimensions do not match."
            )

        current_mean = np.mean(
            current_vectors, axis=0
        )

        standardized_difference = (
            current_mean - self.reference_mean
        ) / self.reference_std

        distance = np.sqrt(
            np.mean(standardized_difference ** 2)
        )

        drift_score = distance / (1 + distance)

        return float(drift_score)
