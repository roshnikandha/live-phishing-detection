
import numpy as np
import pytest

from src.drift.confidence_monitor import ConfidenceMonitor


def test_no_confidence_drift():
    reference = [0.95, 0.96, 0.97, 0.98]

    monitor = ConfidenceMonitor()
    monitor.fit(reference)

    score = monitor.calculate_deviation(reference)

    assert score == pytest.approx(0.0)


def test_confidence_drop():
    reference = [0.95, 0.96, 0.97, 0.98]
    current = [0.55, 0.56, 0.57, 0.58]

    monitor = ConfidenceMonitor()
    monitor.fit(reference)

    score = monitor.calculate_deviation(current)

    assert score == pytest.approx(0.4 / 1.5)


def test_confidence_variation():
    reference = [0.75, 0.75, 0.75, 0.75]
    current = [0.50, 1.00, 0.50, 1.00]

    monitor = ConfidenceMonitor()
    monitor.fit(reference)

    score = monitor.calculate_deviation(current)

    assert score == pytest.approx(0.25 / 1.5)


def test_without_reference():
    monitor = ConfidenceMonitor()

    with pytest.raises(RuntimeError):
        monitor.calculate_deviation([0.8, 0.9])


def test_invalid_confidence():
    monitor = ConfidenceMonitor()

    with pytest.raises(ValueError):
        monitor.fit([0.8, 1.5])


def test_empty_confidence():
    monitor = ConfidenceMonitor()

    with pytest.raises(ValueError):
        monitor.fit([])


def test_nan_confidence():
    monitor = ConfidenceMonitor()

    with pytest.raises(ValueError):
        monitor.fit([0.9, np.nan])


def test_invalid_dimensions():
    monitor = ConfidenceMonitor()

    with pytest.raises(ValueError):
        monitor.fit([[0.8, 0.9]])


def test_confidence_increase():
    monitor = ConfidenceMonitor()
    monitor.fit([0.6, 0.6])

    score = monitor.calculate_deviation([0.9, 0.9])

    assert score == pytest.approx(0.3 / 1.5)
