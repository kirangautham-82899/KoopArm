"""Measure how well the arm recovered from a push."""

from dataclasses import dataclass

import numpy as np

from kooparm.push import Push
from kooparm.simulation import Episode


@dataclass(frozen=True)
class Recovery:
    rmse: float  # typical error in the window after the push begins (m)
    peak: float  # largest error in the same window (m)
    time: float | None  # time from the push beginning to being back for good (s)


def measure_recovery(
    episode: Episode, push: Push, window: float = 2.0, tolerance: float = 0.01
) -> Recovery:
    """Measure the error from the moment the push begins.

    window: how long to measure for (s). Keep it the same when comparing controllers.
    tolerance: the arm is "back" once its error stays within this distance (m).

    The recovery time is None if the arm is not back by the end of the window.
    """
    if push.start + window > episode.times[-1] + 1e-9:
        raise ValueError("the episode ends before the window does")
    inside = (episode.times >= push.start - 1e-9) & (episode.times <= push.start + window + 1e-9)
    times, errors = episode.times[inside], episode.errors[inside]

    outside_tolerance = np.flatnonzero(errors > tolerance)
    if outside_tolerance.size == 0:
        recovery_time = 0.0  # never knocked out of tolerance
    elif outside_tolerance[-1] == len(errors) - 1:
        recovery_time = None  # still out at the end
    else:
        recovery_time = float(times[outside_tolerance[-1] + 1] - push.start)

    return Recovery(
        rmse=float(np.sqrt(np.mean(errors**2))), peak=float(errors.max()), time=recovery_time
    )
