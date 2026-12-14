
import numpy as np
import pytest

from src.drift.drift_detector import DriftDetector
from src.drift.adaptive_retrainer import AdaptiveRetrainer
from src.drift.config import (
    WINDOW_SIZE,
    SUSTAINED_DRIFT_WINDOWS,
)


class SimulatedModel:
    """Simulate an adaptive phishing detection model."""

    def __init__(self, updated_score=0.94):
        self.score = 0.85
        self.updated_score = updated_score
        self.training_calls = 0

    def save_state(self):
        return {"score": self.score}

    def restore_state(self, state):
        self.score = state["score"]

    def evaluate(self, validation_data):
        return self.score

    def selective_fine_tune(
        self,
        training_data,
        epochs,
        learning_rate,
        batch_size,
    ):
        self.training_calls += 1
        self.score = self.updated_score


@pytest.fixture
def traffic_data():

    rng = np.random.default_rng(42)

    reference_vectors = rng.normal(
        loc=0.5,
        scale=0.1,
        size=(WINDOW_SIZE, 4),
    )

    reference_confidences = np.full(
        WINDOW_SIZE, 0.95
    )

    drifted_vectors = reference_vectors + 1.0

    drifted_confidences = np.full(
        WINDOW_SIZE, 0.55
    )

    return (
        reference_vectors,
        reference_confidences,
        drifted_vectors,
        drifted_confidences,
    )


def test_complete_adaptation_pipeline(traffic_data):

    (
        reference_vectors,
        reference_confidences,
        drifted_vectors,
        drifted_confidences,
    ) = traffic_data

    model = SimulatedModel()
    detector = DriftDetector()
    retrainer = AdaptiveRetrainer(model)

    # Stage 1: Establish reference baseline
    detector.fit(
        reference_vectors,
        reference_confidences,
    )

    # Stage 2: Normal traffic
    normal_result = detector.detect(
        reference_vectors,
        reference_confidences,
    )

    assert normal_result["drift_detected"] is False
    assert normal_result["trigger_retraining"] is False

    # Stage 3: Sustained drift
    for i in range(SUSTAINED_DRIFT_WINDOWS):

        drift_result = detector.detect(
            drifted_vectors,
            drifted_confidences,
        )

        if i < SUSTAINED_DRIFT_WINDOWS - 1:
            assert drift_result["trigger_retraining"] is False

    assert drift_result["trigger_retraining"] is True

    # Stage 4: Simulate selective retraining
    retrain_result = retrainer.retrain(
        drift_result=drift_result,
        training_data=[],
        validation_data=[],
    )

    assert retrain_result["status"] == "success"
    assert model.training_calls == 1
    assert model.score == 0.94

    # Stage 5: Simulate refreshed model outputs
    updated_vectors = drifted_vectors.copy()

    updated_confidences = np.full(
        WINDOW_SIZE, 0.96
    )

    # Stage 6: Refresh reference baseline
    detector.fit(
        updated_vectors,
        updated_confidences,
    )

    # Stage 7: Resume monitoring
    recovery_result = detector.detect(
        updated_vectors,
        updated_confidences,
    )

    assert recovery_result["drift_detected"] is False
    assert recovery_result["trigger_retraining"] is False
    assert detector.retraining_pending is False


def test_pipeline_rollback(traffic_data):

    (
        reference_vectors,
        reference_confidences,
        drifted_vectors,
        drifted_confidences,
    ) = traffic_data

    # Simulate unsuccessful retraining
    model = SimulatedModel(updated_score=0.65)

    detector = DriftDetector()
    retrainer = AdaptiveRetrainer(model)

    detector.fit(
        reference_vectors,
        reference_confidences,
    )

    for _ in range(SUSTAINED_DRIFT_WINDOWS):

        drift_result = detector.detect(
            drifted_vectors,
            drifted_confidences,
        )

    assert drift_result["trigger_retraining"] is True

    result = retrainer.retrain(
        drift_result,
        [],
        [],
    )

    assert result["status"] == "rolled_back"
    assert model.score == 0.85

    # Resolve retraining request without
    # replacing the original reference baseline
    detector.reset()

    assert detector.retraining_pending is False

    normal_result = detector.detect(
        reference_vectors,
        reference_confidences,
    )

    assert normal_result["drift_detected"] is False


def test_temporary_drift_no_retraining(traffic_data):

    (
        reference_vectors,
        reference_confidences,
        drifted_vectors,
        drifted_confidences,
    ) = traffic_data

    model = SimulatedModel()
    detector = DriftDetector()
    retrainer = AdaptiveRetrainer(model)

    detector.fit(
        reference_vectors,
        reference_confidences,
    )

    # One abnormal window
    result = detector.detect(
        drifted_vectors,
        drifted_confidences,
    )

    retrain_result = retrainer.retrain(
        result,
        [],
        [],
    )

    assert retrain_result["status"] == "skipped"

    # Normal traffic returns
    result = detector.detect(
        reference_vectors,
        reference_confidences,
    )

    assert result["consecutive_drift_windows"] == 0
    assert model.training_calls == 0
