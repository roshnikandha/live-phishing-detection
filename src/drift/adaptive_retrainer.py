
import logging
import math
from typing import Protocol

from .config import (
    RETRAIN_EPOCHS,
    RETRAIN_LEARNING_RATE,
    RETRAIN_BATCH_SIZE,
)


logger = logging.getLogger(__name__)


class ModelAdapter(Protocol):
    """Interface required from the ML model."""

    def save_state(self):
        ...

    def restore_state(self, state):
        ...

    def evaluate(self, validation_data):
        ...

    def selective_fine_tune(
        self,
        training_data,
        epochs,
        learning_rate,
        batch_size,
    ):
        ...


class AdaptiveRetrainer:
    """Coordinate selective model retraining."""

    def __init__(self, model, max_performance_drop=0.0):

        if not 0 <= max_performance_drop <= 1:
            raise ValueError(
                "Invalid performance drop tolerance."
            )

        self.model = model
        self.max_performance_drop = max_performance_drop

        self.is_retraining = False
        self.retraining_count = 0
        self.history = []

    def _evaluate(self, validation_data):
        """Validate the model evaluation score."""

        score = float(
            self.model.evaluate(validation_data)
        )

        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(
                "Evaluation score must be between 0 and 1."
            )

        return score

    def retrain(
        self,
        drift_result,
        training_data,
        validation_data,
    ):
        """Perform retraining when sustained drift occurs."""

        if not drift_result.get("trigger_retraining", False):
            return {
                "status": "skipped",
                "reason": "No retraining trigger",
            }

        if self.is_retraining:
            return {
                "status": "skipped",
                "reason": "Retraining already in progress",
            }

        self.is_retraining = True

        backup_state = None
        backup_created = False
        before_score = None

        try:
            # Save original model state
            backup_state = self.model.save_state()
            backup_created = True

            # Evaluate original model
            before_score = self._evaluate(
                validation_data
            )

            logger.info(
                "Starting selective retraining."
            )

            # Fine-tune only designated model branches
            self.model.selective_fine_tune(
                training_data=training_data,
                epochs=RETRAIN_EPOCHS,
                learning_rate=RETRAIN_LEARNING_RATE,
                batch_size=RETRAIN_BATCH_SIZE,
            )

            # Evaluate updated model
            after_score = self._evaluate(
                validation_data
            )

            performance_change = (
                after_score - before_score
            )

            # Reject model if performance deteriorates
            if (
                performance_change
                < -self.max_performance_drop
            ):
                self.model.restore_state(
                    backup_state
                )

                result = {
                    "status": "rolled_back",
                    "before_score": before_score,
                    "after_score": after_score,
                    "performance_change": performance_change,
                }

            else:
                self.retraining_count += 1

                result = {
                    "status": "success",
                    "before_score": before_score,
                    "after_score": after_score,
                    "performance_change": performance_change,
                    "retraining_count": self.retraining_count,
                }

            self.history.append(result.copy())

            return result

        except Exception as error:

            logger.exception("Retraining failed.")

            status = "failed"

            if backup_created:
                try:
                    self.model.restore_state(
                        backup_state
                    )
                except Exception:
                    logger.exception("Rollback failed.")
                    status = "rollback_failed"

            result = {
                "status": status,
                "error": str(error),
                "before_score": before_score,
            }

            self.history.append(result.copy())

            return result

        finally:
            self.is_retraining = False

    def get_history(self):
        """Return retraining event history."""

        return [
            result.copy()
            for result in self.history
        ]
