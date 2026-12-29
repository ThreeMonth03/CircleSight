"""The easy way through a slider: from dot to dot, not after the ball.

The game asks for the ball only at the dots, turns and end of a slider. In
between, the cursor may stay behind or cut corners, as people do. A ball that
runs through a maze, or all over the screen, needs no fast hand then.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

STEP_MS = 4.0
# How far from the ball, in radii of a note. The game follows it up to 2.4,
# but once it was lost only within one. Hands are not exact, so stay closer.
AT_A_CHECK, BETWEEN = 0.4, 1.4
SMOOTHINGS = 60  # As many steps as this take part in one bend.


def easy_way(
    ball: np.ndarray,
    checks: Sequence[int],
    radius: float,
    fastest_px: float,
) -> np.ndarray:
    """The nearly shortest way that the game accepts, as complex points.

    `ball` lists where the ball is at every step, and `checks` the steps where
    the game asks for it. Where even the short way after the ball would be
    faster than `fastest_px` a step, the cursor lets go of it and waits at the
    next dot.
    """
    steps = np.arange(len(ball))
    stops = np.unique([0, *checks, len(ball) - 1])
    slack = np.full(len(ball), BETWEEN * radius)
    slack[stops] = AT_A_CHECK * radius
    straight = np.interp(steps, stops, ball[stops].real) + 1j * np.interp(
        steps, stops, ball[stops].imag
    )
    way = _tightened(straight, ball, slack)
    too_fast = np.abs(np.diff(way)) > fastest_px
    for first, last in zip(stops[:-1], stops[1:], strict=True):
        if too_fast[first:last].any():
            slack[first + 1 : last] = np.inf
    if np.isinf(slack).any():
        way = _tightened(straight, ball, slack)
    return way


def _tightened(
    way: np.ndarray, ball: np.ndarray, slack: np.ndarray
) -> np.ndarray:
    """Pull the way tight like a string, but never too far from the ball."""
    way = _near(way, ball, slack)
    for _ in range(SMOOTHINGS):
        way[1:-1] = (way[:-2] + way[2:]) / 2
        way = _near(way, ball, slack)
    return way


def _near(way: np.ndarray, ball: np.ndarray, slack: np.ndarray) -> np.ndarray:
    away = way - ball
    apart = np.maximum(np.abs(away), 1e-9)
    return ball + away * np.minimum(1.0, slack / apart)
