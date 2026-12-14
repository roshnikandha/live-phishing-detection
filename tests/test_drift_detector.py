
import numpy as np
import pytest

from src.drift.drift_detector import DriftDetector
from src.drift.config import WINDOW_SIZE


@pytest.fixture
def reference_data():
    rng = np.random.default_rng(42)

    vectors = rng.normal(
        loc=0.5,
        scale=0.1,
        size=(WINDOW_SIZE, 4)
    )

    confidences = np.full(WINDOW_SIZE, 0.95)

    return vectors, confidences


@pytest.fixture
def detector(reference_data):
    vectors, confidences = reference_data

    model = DriftDetector()
    model.fit(vectors, confidences)

    return model


def test_no_drift(detector, reference_data):
    vectors, confidences = reference_data

    result = detector.detect(vectors, confidences)

    assert result["drift_score"] == pytest.approx(0.0)
    assert result["drift_detected"] is False
    assert result["trigger_retraining"] is False


def test_single_drift_window(detector, reference_data):
    vectors, _ = reference_data

    shifted_vectors = vectors + 1.0
    low_confidence = np.full(WINDOW_SIZE, 0.55)

    result = detector.detect(
        shifted_vectors,
        low_confidence
    )

    assert result["drift_detected"] is True
    assert result["consecutive_drift_windows"] == 1
    assert result["trigger_retraining"] is False


def test_sustained_drift(detector, reference_data):
    vectors, _ = reference_data

    shifted_vectors = vectors + 1.0
    low_confidence = np.full(WINDOW_SIZE, 0.55)

    first = detector.detect(
        shifted_vectors, low_confidence
    )

    second = detector.detect(
        shifted_vectors, low_confidence
    )

    third = detector.detect(
        shifted_vectors, low_confidence
    )

    assert first["trigger_retraining"] is False
    assert second["trigger_retraining"] is False
    assert third["trigger_retraining"] is True
    assert third["sustained_drift"] is True


def test_counter_reset(detector, reference_data):
    vectors, confidences = reference_data

    detector.detect(
        vectors + 1.0,
        np.full(WINDOW_SIZE, 0.55)
    )

    result = detector.detect(vectors, confidences)

    assert result["consecutive_drift_windows"] == 0
    assert result["sustained_drift"] is False


def test_duplicate_trigger(detector, reference_data):
    vectors, _ = reference_data

    results = []

    for _ in range(5):
        result = detector.detect(
            vectors + 1.0,
            np.full(WINDOW_SIZE, 0.55)
        )

        results.append(result)

    triggers = sum(
        result["trigger_retraining"]
        for result in results
    )

    assert triggers == 1


def test_manual_reset(detector, reference_data):
    vectors, _ = reference_data

    for _ in range(3):
        detector.detect(
            vectors + 1.0,
            np.full(WINDOW_SIZE, 0.55)
        )

    detector.reset()

    assert detector.drift_counter == 0
    assert detector.retraining_pending is False


def test_without_fit(reference_data):
    vectors, confidences = reference_data

    detector = DriftDetector()

    with pytest.raises(RuntimeError):
        detector.detect(vectors, confidences)


def test_history(detector, reference_data):
    vectors, confidences = reference_data

    detector.detect(vectors, confidences)
    detector.detect(vectors, confidences)

    history = detector.get_history()

    assert len(history) == 2


def test_mismatched_samples(detector, reference_data):
    vectors, confidences = reference_data

    with pytest.raises(ValueError):
        detector.detect(
            vectors,
            confidences[:-1]
        )


def test_invalid_window_size(detector, reference_data):
    vectors, confidences = reference_data

    with pytest.raises(ValueError):
        detector.detect(
            vectors[:-1],
            confidences[:-1]
        )
