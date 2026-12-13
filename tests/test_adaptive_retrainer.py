
import pytest

from src.drift.adaptive_retrainer import AdaptiveRetrainer


class MockModel:
    """Simulate an ML model for retraining tests."""

    def __init__(
        self,
        initial_score=0.85,
        updated_score=0.92,
        fail_training=False,
    ):
        self.score = initial_score
        self.updated_score = updated_score
        self.fail_training = fail_training

        self.training_calls = 0
        self.restore_calls = 0

    def save_state(self):
        return {"score": self.score}

    def restore_state(self, state):
        self.score = state["score"]
        self.restore_calls += 1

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

        if self.fail_training:
            raise RuntimeError("Training failed")


@pytest.fixture
def trigger():
    return {"trigger_retraining": True}


def test_no_retraining_trigger():
    model = MockModel()
    retrainer = AdaptiveRetrainer(model)

    result = retrainer.retrain(
        {"trigger_retraining": False},
        [],
        [],
    )

    assert result["status"] == "skipped"
    assert model.training_calls == 0


def test_successful_retraining(trigger):
    model = MockModel(
        initial_score=0.85,
        updated_score=0.92,
    )

    retrainer = AdaptiveRetrainer(model)

    result = retrainer.retrain(trigger, [], [])

    assert result["status"] == "success"
    assert result["before_score"] == 0.85
    assert result["after_score"] == 0.92
    assert retrainer.retraining_count == 1


def test_performance_rollback(trigger):
    model = MockModel(
        initial_score=0.90,
        updated_score=0.70,
    )

    retrainer = AdaptiveRetrainer(model)

    result = retrainer.retrain(trigger, [], [])

    assert result["status"] == "rolled_back"
    assert model.score == 0.90
    assert model.restore_calls == 1
    assert retrainer.retraining_count == 0


def test_training_failure(trigger):
    model = MockModel(fail_training=True)

    retrainer = AdaptiveRetrainer(model)

    result = retrainer.retrain(trigger, [], [])

    assert result["status"] == "failed"
    assert model.score == 0.85
    assert model.restore_calls == 1
    assert retrainer.is_retraining is False


def test_duplicate_retraining(trigger):
    model = MockModel()
    retrainer = AdaptiveRetrainer(model)

    retrainer.is_retraining = True

    result = retrainer.retrain(trigger, [], [])

    assert result["status"] == "skipped"
    assert model.training_calls == 0


def test_retraining_history(trigger):
    model = MockModel()
    retrainer = AdaptiveRetrainer(model)

    retrainer.retrain(trigger, [], [])

    history = retrainer.get_history()

    assert len(history) == 1
    assert history[0]["status"] == "success"


def test_retraining_flag_reset(trigger):
    model = MockModel()
    retrainer = AdaptiveRetrainer(model)

    retrainer.retrain(trigger, [], [])

    assert retrainer.is_retraining is False


def test_invalid_evaluation_score(trigger):
    model = MockModel(updated_score=float("nan"))

    retrainer = AdaptiveRetrainer(model)

    result = retrainer.retrain(trigger, [], [])

    assert result["status"] == "failed"
    assert model.score == 0.85


def test_performance_tolerance(trigger):
    model = MockModel(
        initial_score=0.90,
        updated_score=0.89,
    )

    retrainer = AdaptiveRetrainer(
        model,
        max_performance_drop=0.02,
    )

    result = retrainer.retrain(trigger, [], [])

    assert result["status"] == "success"


def test_rollback_failure(trigger):

    class BrokenRestoreModel(MockModel):

        def restore_state(self, state):
            raise RuntimeError("Restore failed")

    model = BrokenRestoreModel(
        fail_training=True
    )

    retrainer = AdaptiveRetrainer(model)

    result = retrainer.retrain(trigger, [], [])

    assert result["status"] == "rollback_failed"
    assert retrainer.is_retraining is False
