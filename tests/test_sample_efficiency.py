"""Checks the saved results of the final experiment, and how they are averaged."""

import json

import pytest

from examples.sample_efficiency import (
    KOOPMAN_SAMPLES, PPO_SAMPLES, PUSHES, RESULTS, SEEDS, summarise,
)


def test_saved_results_are_complete():
    rows = json.loads(RESULTS.read_text())
    for method, sizes in (("Koopman-MPC", KOOPMAN_SAMPLES), ("PPO", PPO_SAMPLES)):
        points = summarise(rows)[method]
        assert len(points) == len(sizes)
        assert all(tests == len(SEEDS) * PUSHES for *_, tests in points)


def test_averages_match_a_hand_calculation():
    rows = [
        {"method": "PPO", "samples": 100, "rmse": 10.0, "recovered": PUSHES},
        {"method": "PPO", "samples": 100, "rmse": 30.0, "recovered": PUSHES - 1},
        {"method": "Koopman-MPC", "samples": 100, "rmse": 99.0, "recovered": 0},
    ]
    assert summarise(rows)["PPO"] == [(100, pytest.approx(20.0), 10.0, 30.0, 2 * PUSHES - 1, 2 * PUSHES)]
