"""How long the ball of a slider still runs, told from its way and its speed.

Where several sliders run at once, this tells which end comes first. One look
at what is left of a way is often wrong, where it crosses itself or a head
hides it. But a ball keeps its speed, so that all looks should tell the same
moment of the end, and the middle one of them is right.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from osu_vision.perception.reading import Detection, Way

LOST_MS = 80.0  # A ball unseen for so long has ended.
# It is looked for this close to where it must be, and somewhat further away
# while its speed is unknown.
CLOSE_PX, FASTEST_PX_MS = 10.0, 1.5
SPEED_MS, LEAST_MS = 200.0, 30.0  # Its speed is that of so long ago till now.
LOOKS, FEWEST_LOOKS = 15, 3  # How often its way was seen to the end.
SAME_END_PX = 10.0
TURNED_PX = 16.0  # So close to the end it was, before it turned round.
SLOWEST_PX_MS, LONGEST_MS = 0.01, 10_000.0


def _length(way: Way) -> float:
    return float(np.abs(np.diff([0j, *way.steps])).sum())


@dataclass
class _Rolling:
    # Where it was, and when.
    passed: deque[tuple[float, complex]] = field(
        default_factory=lambda: deque(maxlen=60)
    )
    # When its way was seen to the end: how long it was, and where it ended.
    looks: deque[tuple[float, float, complex]] = field(
        default_factory=lambda: deque(maxlen=LOOKS)
    )
    way: Way | None = None

    @property
    def seen_ms(self) -> float:
        return self.passed[-1][0]

    def gap(self, ball: Detection, now_ms: float) -> float:
        """How far from the expected place this is, or infinity: too far."""
        before_ms, spot = self.passed[-1]
        elapsed, speed = now_ms - before_ms, self.speed()
        away = complex(ball.x, ball.y) - spot
        if speed is None or self.way is None:
            gap, most = abs(away), CLOSE_PX + FASTEST_PX_MS * elapsed
        else:
            went = speed * elapsed
            gap, most = abs(away - _along(self.way, went)), CLOSE_PX + went / 2
        return gap if gap < most else np.inf

    def look(self, ball: Detection, now_ms: float) -> None:
        spot = complex(ball.x, ball.y)
        if self._turned(ball):
            self.looks.clear()
            self.passed.clear()
        self.passed.append((now_ms, spot))
        self.way = ball.way
        if ball.way is not None and ball.way.whole:
            end = spot + ball.way.steps[-1]
            self.looks.append((now_ms, _length(ball.way), end))

    def _turned(self, ball: Detection) -> bool:
        """Whether it came to its end and now goes somewhere else."""
        if len(self.looks) < FEWEST_LOOKS or ball.way is None:
            return False
        spot, end = complex(ball.x, ball.y), self._end()
        others = abs(spot + ball.way.steps[-1] - end) > SAME_END_PX
        return others and self._nearest_px(end) < TURNED_PX

    def _nearest_px(self, end: complex) -> float:
        return min(abs(spot - end) for _, spot in list(self.passed)[-3:])

    def speed(self) -> float | None:
        """Pixels per millisecond."""
        until_ms = self.seen_ms
        recent = [
            (when, spot)
            for when, spot in self.passed
            if until_ms - when <= SPEED_MS
        ]
        lasted = until_ms - recent[0][0]
        if lasted < LEAST_MS:
            return None
        # Not from every place to the next: they are not that exact.
        spots = np.array([spot for _, spot in recent])
        spots = spots[np.linspace(0, len(spots) - 1, 4).astype(int)]
        return float(np.abs(np.diff(spots)).sum() / lasted)

    def _end(self) -> complex:
        """Where most looks saw the end."""
        ends = np.array([end for _, _, end in self.looks])
        agree = np.abs(ends[:, None] - ends) < SAME_END_PX
        return complex(ends[agree.sum(1).argmax()])

    def left_ms(self, now_ms: float) -> float | None:
        speed = self.speed()
        if len(self.looks) < FEWEST_LOOKS or not speed:
            return None
        if speed < SLOWEST_PX_MS:
            return None
        end = self._end()
        ends_ms = [
            when + length / speed
            for when, length, seen in self.looks
            if abs(seen - end) < SAME_END_PX
        ]
        if len(ends_ms) < FEWEST_LOOKS:
            return None
        return float(np.clip(np.median(ends_ms) - now_ms, 0.0, LONGEST_MS))


def _along(way: Way, distance: float) -> complex:
    """The point after so many pixels, from where the way begins."""
    points = np.array([0j, *way.steps], np.complex128)
    along = np.append(0.0, np.cumsum(np.abs(np.diff(points))))
    return complex(np.interp(distance, along, points))


class Rollings:
    """Every ball on the screen."""

    def __init__(self) -> None:
        self._balls: list[_Rolling] = []

    def look(
        self, now_ms: float, balls: Sequence[Detection]
    ) -> list[float | None]:
        """How long each of these still runs to the end of its way, or None.

        Where the ball turns round there, that is the time of the turn.
        """
        self._balls = [
            known for known in self._balls if now_ms - known.seen_ms < LOST_MS
        ]
        pairs = sorted(
            (known.gap(ball, now_ms), number, place)
            for number, known in enumerate(self._balls)
            for place, ball in enumerate(balls)
        )
        found: dict[int, int] = {}
        for gap, number, place in pairs:
            taken = number in found.values() or place in found
            if np.isfinite(gap) and not taken:
                found[place] = number
        left = []
        for place, ball in enumerate(balls):
            if place not in found:
                found[place] = len(self._balls)
                self._balls.append(_Rolling())
            known = self._balls[found[place]]
            known.look(ball, now_ms)
            left.append(known.left_ms(now_ms))
        return left
