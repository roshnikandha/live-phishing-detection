
import numpy as np
import pytest

from src.drift.latent_monitor import LatentMonitor


def test_no_drift():
    reference = np.array([
        [0.2, 0.3, 0.4],
        [0.3, 0.4, 0.5],
        [0.4, 0.5, 0.6]
    ])

    monitor = LatentMonitor()
    monitor.fit(reference)

    score = monitor.calculate_deviation(reference)

    assert score == pytest.approx(0.0)


def test_significant_drift():
    reference = np.array([
        [0.2, 0.3, 0.4],
        [0.3, 0.4, 0.5],
        [0.4, 0.5, 0.6]
    ])

    current = reference + 0.5

    monitor = LatentMonitor()
    monitor.fit(reference)

    score = monitor.calculate_deviation(current)

    assert 0.5 < score < 1.0


def test_without_reference():
    monitor = LatentMonitor()

    with pytest.raises(RuntimeError):
        monitor.calculate_deviation([[0.1, 0.2]])


def test_dimension_mismatch():
    monitor = LatentMonitor()
    monitor.fit([[0.1, 0.2], [0.3, 0.4]])

    with pytest.raises(ValueError):
        monitor.calculate_deviation([[0.1, 0.2, 0.3]])


def test_invalid_input():
    monitor = LatentMonitor()

    with pytest.raises(ValueError):
        monitor.fit([[np.nan, 0.2]])


def test_constant_reference():
    monitor = LatentMonitor()
    monitor.fit([[0.2, 0.3], [0.2, 0.3]])

    score = monitor.calculate_deviation(
        [[0.2, 0.3]]
    )

    assert score == pytest.approx(0.0)
