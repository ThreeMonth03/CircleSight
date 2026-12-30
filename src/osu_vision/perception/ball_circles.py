"""Where the circle around the ball of a slider may pass for a ring.

It is there while the ball rolls, and closes and fades once the slider ends,
just as the ring of a note does. The next note often lies right there.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence

from osu_vision.perception.reading import Detection

LINGERS_MS = 250.0
WITHIN = 3.5  # Of its middle, in note radii.


class BallCircles:
    def __init__(self):
        self._balls: deque[tuple[float, Detection]] = deque()

    def add(self, now_ms: float, balls: Sequence[Detection]) -> None:
        self._balls.extend((now_ms, ball) for ball in balls)
        while self._balls and now_ms - self._balls[0][0] > LINGERS_MS:
            self._balls.popleft()

    def near(self, head: Detection) -> bool:
        return any(
            math.hypot(head.x - ball.x, head.y - ball.y) < WITHIN * head.radius
            for _, ball in self._balls
        )
