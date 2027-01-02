"""How long notes stay on the screen, told from how fast they close or fade.

This time is the same for all notes of a map, so one clear note is enough to
know it for those that hide each other. With HD it also tells when a note that
has just vanished is due.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from osu_vision.perception.ball_circles import BallCircles
from osu_vision.perception.fading import Fading
from osu_vision.perception.reading import Detection

SAME_PX, ALONE_PX = 3.0, 8.0
LOST_MS = 60.0  # A note unseen for so long is finished.
# Approaches that read well. In the real game a note that is still coming in
# with HD reads too early: up to 0.85, notes seemed to stay 11 % shorter in
# four plays; up to 0.75, 2 %.
CLEAR, CLEAR_HIDDEN = (0.08, 0.9), (0.4, 0.75)
# A background that shows during breaks holds shapes that look like notes, but
# they score about 0.5. Of the real notes, 99 in 100 score more than this.
SURE = 0.6
GROWN = 0.03  # An approach that rises by more belongs to another note.
FEWEST_LOOKS, MOST_BENT = 4, 0.02
# Of the looks at a ring, one in so many may lie off the line. While a note
# comes up it can read too early, and that spoilt a whole ring of a real play.
# But it must be followed for long: misreadings in a crowd never are.
FEW_ARE_ODD, LONG_WAY = 5, 0.4
# How far a note must be followed. Notes with HD that hide each other look like
# one, whose fading stands still or jumps before long.
LEAST_WAY, LEAST_WAY_HIDDEN = 0.12, 0.24
LEAST_WAY_CLOSING = 0.3  # While it is still to be seen.
POSSIBLE_MS = 150.0, 3000.0
# One ring tells this time fairly well, one note that fades badly. But a whole
# song of fading notes is off by a few percent only, always to the same side.
RINGS, FADES = 16, 200
SURPRISED, OTHER_MAP = 4, 0.15  # So many rings in a row, so far off.
FADES_SURPRISED, OTHER_FADES = 8, 0.2
# With HD the first note of a map still has its ring. One that shows after so
# many notes have faded is a misreading, unless nothing came up for long.
SETTLED, BETWEEN_MAPS_MS = 8, 10_000.0
# Without HD a note at the edge of the light can pass for one that fades. So
# fades count only while they are at least this share of the latest notes.
LATEST, FADING = 8, 0.25
LIKELY = 1.25  # A ring that is further from the fading notes is wrong.
# A short stay leaves few looks at a ring. At this one, both count the same.
EVEN_MS = 300.0
# Lone notes measured by their brightness replace all others that fade, once
# there are so many and their middle half is this close together. They are
# better than a ring, except for long stays.
FEWEST_LIT, AGREED = 4, 0.2
EVEN_LIT_MS = 900.0


@dataclass
class _Watched:
    x: float
    y: float
    least_way: float
    fades: bool
    looks: list[tuple[float, float]] = field(default_factory=list)

    def is_at(self, head: Detection, within_px: float) -> bool:
        return np.hypot(self.x - head.x, self.y - head.y) < within_px


class _Ring(NamedTuple):
    stay_ms: float
    way: float  # How much of the approach was seen.


def _middle(rings: Sequence[_Ring]) -> float:
    """The median, where a ring that was seen for longer counts for more.

    Something may hide the first note for a moment. It is then followed twice,
    and the shorter part can read 17 % off.
    """
    ordered = sorted(rings)
    weights = np.cumsum([ring.way**2 for ring in ordered])
    return ordered[int(np.searchsorted(weights, weights[-1] / 2))].stay_ms


def _way_of(one: _Watched) -> float:
    return one.looks[0][1] - one.looks[-1][1]


def _stay_of(one: _Watched) -> float | None:
    """The whole time that a note stays, if its looks lie on a line."""
    if len(one.looks) < FEWEST_LOOKS or _way_of(one) < one.least_way:
        return None
    times, approaches = np.array(one.looks).T
    times = times - times[0]
    clear = not one.fades and _way_of(one) > LONG_WAY
    odd = len(times) // FEW_ARE_ODD if clear else 0
    for _ in range(odd + 1):
        slope, start = np.polyfit(times, approaches, 1)
        off = approaches - (start + slope * times)
        if np.std(off) <= MOST_BENT:
            break
        worst = np.argmax(np.abs(off))
        times, approaches = np.delete([times, approaches], worst, axis=1)
    else:
        return None
    stay = -1 / slope if slope < 0 else 0.0
    return stay if POSSIBLE_MS[0] < stay < POSSIBLE_MS[1] else None


class Pace:
    """Watches every note that lies alone."""

    def __init__(self):
        self._watched: list[_Watched] = []
        self._first: list[_Watched] = []  # Rings, while nothing is known.
        self._rings: deque[_Ring] = deque(maxlen=RINGS)
        self._fades: deque[float] = deque(maxlen=FADES)
        self._faded: deque[bool] = deque(maxlen=LATEST)
        self._lit: deque[float] = deque(maxlen=FADES)
        self._fading = Fading()
        self._circles = BallCircles()
        self._rings_in_a_row = 0
        self._odd_ring: _Ring | None = None  # Perhaps of the next map.
        self._faded_ms = np.inf  # When the last note that fades came up.

    @property
    def ms(self) -> float | None:
        """From the first sight of a note until it is due, once known."""
        if not self._fades or np.mean(self._faded) < FADING:
            return _middle(self._rings) if self._rings else self._guess()
        lit = _agree(self._lit)
        faded = float(np.median(self._lit if lit else self._fades))
        near = [
            ring
            for ring in self._rings
            if 1 / LIKELY < ring.stay_ms / faded < LIKELY
        ]
        if not near:
            return faded
        trust = 1 / (1 + ((EVEN_LIT_MS if lit else EVEN_MS) / faded) ** 3)
        return faded + trust * (_middle(near) - faded)

    def add(
        self,
        now_ms: float,
        heads: Sequence[Detection],
        balls: Sequence[Detection] = (),
    ) -> None:
        self._circles.add(now_ms, balls)
        for stay in self._fading.add(now_ms, heads):
            self._learn_light(stay)
        knows = bool(self._rings or self._fades)
        for head in heads:
            if not self._is_clear(head):
                continue
            if not knows and not head.hidden:
                self._look(now_ms, head, self._first)
            if self._alone(head, heads):
                self._look(now_ms, head, self._watched)
        for one in self._watched[:]:
            if now_ms - one.looks[-1][0] > LOST_MS:
                self._watched.remove(one)
                self._learn(one)

    def _learn(self, one: _Watched) -> None:
        """From a note that is not seen any more."""
        stay, came_ms = _stay_of(one), one.looks[0][0]
        if one.fades:
            self._faded_ms = came_ms
        if stay is None:
            return
        self._faded.append(one.fades)
        if one.fades:
            self._learn_fade(stay)
        else:
            self._learn_ring(_Ring(stay, _way_of(one)), came_ms)

    def _is_clear(self, head: Detection) -> bool:
        first, last = CLEAR_HIDDEN if head.hidden else CLEAR
        if not first < head.approach < last or head.score <= SURE:
            return False
        return head.hidden or not self._circles.near(head)

    def _alone(self, head: Detection, heads: Sequence[Detection]) -> bool:
        near = [
            np.hypot(head.x - other.x, head.y - other.y) < ALONE_PX
            for other in heads
        ]
        return sum(near) == 1

    def _guess(self) -> float | None:
        """By the rings that are still closing, even in a crowd.

        A map can begin with a stream, and then no note lies alone for long.
        """
        rings = [
            _Ring(stay, _way_of(one))
            for one in self._first
            if _way_of(one) > LEAST_WAY_CLOSING and (stay := _stay_of(one))
        ]
        return _middle(rings) if rings else None

    def _look(
        self, now_ms: float, head: Detection, watched: list[_Watched]
    ) -> None:
        for one in watched:
            fits = head.approach <= one.looks[-1][1] + GROWN
            if fits and one.is_at(head, SAME_PX):
                one.looks.append((now_ms, head.approach))
                return
        least = LEAST_WAY_HIDDEN if head.hidden else LEAST_WAY
        looks = [(now_ms, head.approach)]
        watched.append(_Watched(head.x, head.y, least, head.hidden, looks))

    def _learn_ring(self, ring: _Ring, came_ms: float) -> None:
        self._rings_in_a_row += 1
        if came_ms - self._faded_ms > BETWEEN_MAPS_MS:
            self._begin_map()
        if len(self._fades) >= SETTLED:
            if self._rings_in_a_row < SURPRISED:
                self._odd_ring = ring
                return
            self._begin_map()  # One without HD.
        self._rings.append(ring)
        stays = [known.stay_ms for known in self._rings]
        if _all_differ(stays, SURPRISED, OTHER_MAP):
            self._begin_map(rings=list(self._rings)[-SURPRISED:])

    def _learn_fade(self, stay: float) -> None:
        self._rings_in_a_row = 0
        self._fades.append(stay)
        if _all_differ(self._fades, FADES_SURPRISED, OTHER_FADES):
            latest = list(self._fades)[-FADES_SURPRISED:]
            self._begin_map(rings=self._rings_like(latest), fades=latest)

    def _learn_light(self, stay: float) -> None:
        self._lit.append(stay)
        if _all_differ(self._lit, SURPRISED, OTHER_MAP):
            latest = list(self._lit)[-SURPRISED:]
            self._begin_map(rings=self._rings_like(latest), fades=latest)
            self._lit.extend(latest)

    def _rings_like(self, fades: Sequence[float]) -> list[_Ring]:
        """The rings that may be of the same map as these fading notes.

        Crowded notes can all fade wrongly for a while. That is no reason to
        forget a ring that still agrees with them.
        """
        odd = [self._odd_ring] if self._odd_ring else []
        faded = float(np.median(fades))
        near = [
            ring
            for ring in self._rings
            if 1 / LIKELY < ring.stay_ms / faded < LIKELY
        ]
        return near or odd

    def _begin_map(
        self, rings: Sequence[_Ring] = (), fades: Sequence[float] = ()
    ) -> None:
        self._rings = deque(rings, maxlen=RINGS)
        self._fades = deque(fades, maxlen=FADES)
        self._lit.clear()
        self._odd_ring = None
        if not fades:
            self._faded_ms = np.inf


def _agree(stays: Sequence[float]) -> bool:
    if len(stays) < FEWEST_LIT:
        return False
    low, middle, high = np.percentile(stays, [25, 50, 75])
    return bool(high - low < AGREED * middle)


def _all_differ(stays: Sequence[float], latest: int, share: float) -> bool:
    """Whether the latest all lie on the same side of those before them."""
    if len(stays) <= 2 * latest:
        return False
    known = list(stays)
    apart = np.array(known[-latest:]) / np.median(known) - 1
    return bool((apart > share).all() or (apart < -share).all())
