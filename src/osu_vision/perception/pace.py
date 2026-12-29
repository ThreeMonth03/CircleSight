"""How long notes stay on the screen, told from how fast they close or fade.

This time is the same for all notes of a map, so one clear note is enough to
know it for those that hide each other. With HD it also tells when a note that
has just vanished is due.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from osu_vision.perception.reading import Detection

SAME_PX, ALONE_PX = 3.0, 8.0
LOST_MS = 60.0  # A note unseen for so long is finished.
CLEAR, CLEAR_HIDDEN = (0.08, 0.9), (0.45, 0.85)  # Approaches that read well.
# A background that shows during breaks holds shapes that look like notes, but
# they score about 0.5. Of the real notes, 99 in 100 score more than this.
SURE = 0.6
GROWN = 0.03  # An approach that rises by more belongs to another note.
FEWEST_LOOKS, MOST_BENT = 4, 0.02
# How far a note must be followed. Notes with HD that hide each other look like
# one, whose fading stands still or jumps before long.
LEAST_WAY, LEAST_WAY_HIDDEN = 0.12, 0.28
POSSIBLE_MS = 150.0, 3000.0
REMEMBERED, SURPRISED, OTHER_MAP = 16, 4, 0.15
# With HD the first note of a map still has its ring, and tells this time far
# better than all that fade. But it must not be too far away from them.
LIKELY = 0.2


@dataclass
class _Watched:
    x: float
    y: float
    least_way: float
    fades: bool
    looks: list[tuple[float, float]] = field(default_factory=list)

    def is_at(self, head: Detection, within_px: float) -> bool:
        return np.hypot(self.x - head.x, self.y - head.y) < within_px


def _stay_of(one: _Watched) -> float | None:
    """The whole time that a note stays, if its looks lie on a line."""
    times, approaches = np.array(one.looks).T
    way = approaches[0] - approaches[-1]
    if len(times) < FEWEST_LOOKS or way < one.least_way:
        return None
    times = times - times[0]
    slope, start = np.polyfit(times, approaches, 1)
    bent = np.std(approaches - (start + slope * times))
    if slope >= 0 or bent > MOST_BENT:
        return None
    stay = -1 / slope
    return stay if POSSIBLE_MS[0] < stay < POSSIBLE_MS[1] else None


class Pace:
    """Watches every note that lies alone."""

    def __init__(self):
        self._watched: list[_Watched] = []
        # Each with whether it was read from a ring.
        self._stays: deque[tuple[float, bool]] = deque(maxlen=REMEMBERED)
        self._by_ring: float | None = None  # Lasts until another map begins.

    @property
    def ms(self) -> float | None:
        """From the first sight of a note until it is due, once known."""
        if not self._stays:
            return None
        rings = [stay for stay, by_ring in self._stays if by_ring]
        if rings:
            self._by_ring = float(np.median(rings))
        middle = float(np.median([stay for stay, _ in self._stays]))
        if self._by_ring and abs(middle / self._by_ring - 1) < LIKELY:
            return self._by_ring
        return middle

    def add(self, now_ms: float, heads: Sequence[Detection]) -> None:
        for head in heads:
            first, last = CLEAR_HIDDEN if head.hidden else CLEAR
            clear = first < head.approach < last and head.score > SURE
            if clear and self._alone(head, heads):
                self._look(now_ms, head)
        finished = [
            one for one in self._watched if now_ms - one.looks[-1][0] > LOST_MS
        ]
        for one in finished:
            self._watched.remove(one)
            stay = _stay_of(one)
            if stay is not None:
                self._learn(stay, not one.fades)

    def _alone(self, head: Detection, heads: Sequence[Detection]) -> bool:
        near = [
            np.hypot(head.x - other.x, head.y - other.y) < ALONE_PX
            for other in heads
        ]
        return sum(near) == 1

    def _look(self, now_ms: float, head: Detection) -> None:
        for one in self._watched:
            fits = head.approach <= one.looks[-1][1] + GROWN
            if fits and one.is_at(head, SAME_PX):
                one.looks.append((now_ms, head.approach))
                return
        least = LEAST_WAY_HIDDEN if head.hidden else LEAST_WAY
        looks = [(now_ms, head.approach)]
        self._watched.append(
            _Watched(head.x, head.y, least, head.hidden, looks)
        )

    def _learn(self, stay: float, by_ring: bool) -> None:
        """Several surprises in a row mean that another map has begun."""
        self._stays.append((stay, by_ring))
        latest = np.array([stay for stay, _ in self._stays])[-SURPRISED:]
        known = self.ms or stay
        apart = latest / known - 1
        if len(self._stays) > 2 * SURPRISED and (
            (apart > OTHER_MAP).all() or (apart < -OTHER_MAP).all()
        ):
            self._stays = deque(
                list(self._stays)[-SURPRISED:], maxlen=REMEMBERED
            )
            self._by_ring = None
