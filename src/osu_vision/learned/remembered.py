"""Notes that were seen and are still to come, though no longer in sight.

With HD a note fades away long before it is due: at AR 3 more than 300 ms. With
FL it stays dark once the light has left. How long notes stay on the screen is
known, so one that has been seen a few times can be counted down to its end.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from statistics import median

import numpy as np

from osu_vision.learned.joined import ONE_SPOT, QUICK_MS, Joined, Told
from osu_vision.learned.journal import Pressed
from osu_vision.perception.reading import Detection

SAME_PX = 3.0
# Two looks at one note may disagree by so much about when it is due.
SAME_MS, SAME_SHARE = 12.0, 0.1  # The share is of the time that notes stay.
LOOKS, FEWEST_LOOKS = 40, 3  # How many count, and how many a note needs.
# Approaches at which a note that fades is read without leaning to one side:
# it has just come to its full brightness, or it has begun to go.
FAIR = 0.45, 0.7
LATEST = 7  # Of any other note, only so many looks count.
FADES_BELOW = 0.55  # An approach. HD hides no note before that.
BLINK_MS = 60.0  # Anything else that is not seen for longer is gone.
OVERDUE_MS = 100.0
TOO_EARLY_MS, TOO_LATE_MS = 400.0, 200.0  # A press means no note beyond.
# How far the last sight of a slider may be from what is known of it. Its time
# is read from the body alone, which tells little.
LATE_PX, LATE_MS = 5.0, 100.0


@dataclass
class _Known:
    head: Detection  # As it was seen last,
    seen_ms: float  # and when.
    looks: int = 0
    dues_ms: deque[float] = field(default_factory=lambda: deque(maxlen=LOOKS))
    fair_ms: deque[float] = field(default_factory=lambda: deque(maxlen=LOOKS))
    hit: bool = False
    due_ms: float = 0.0
    # Until when all pictures together tell of it, if it is known from them.
    joined_ms: float | None = None
    backed: float = 0.0  # The share of them that do.

    @property
    def sure(self) -> bool:
        return self.joined_ms is not None or self.looks >= FEWEST_LOOKS

    def join(self, told: Told, now_ms: float) -> None:
        self.head, self.seen_ms = told.head, told.seen_ms
        self.due_ms, self.joined_ms = told.due_ms, now_ms
        self.backed = told.backed

    def see(self, head: Detection, now_ms: float, due_ms: float) -> None:
        self.head, self.seen_ms = head, now_ms
        self.joined_ms, self.backed = None, 0.0
        self.looks += 1
        self.dues_ms.append(due_ms)
        if FAIR[0] < head.approach < FAIR[1]:
            self.fair_ms.append(due_ms)
        enough = head.hidden and len(self.fair_ms) >= FEWEST_LOOKS
        chosen = self.fair_ms if enough else list(self.dues_ms)[-LATEST:]
        self.due_ms = median(chosen)

    def is_at(self, x: float, y: float, within_px: float) -> bool:
        return (self.head.x - x) ** 2 + (self.head.y - y) ** 2 < within_px**2

    def may_be(self, end: Detection, due_ms: float) -> bool:
        """Whether this is an end of the same slider."""
        if not self.sure or abs(self.due_ms - due_ms) > LATE_MS:
            return False
        other = end.way.steps[-1] if end.way and end.way.steps else 0j
        return self.is_at(end.x, end.y, LATE_PX) or self.is_at(
            end.x + other.real, end.y + other.imag, LATE_PX
        )


@dataclass(frozen=True)
class Backing:
    """What the other pictures say of a note with HD."""

    share: float = 0.0  # Of the pictures: those that tell of it too.
    later_ms: float = 0.0  # Than read here it is due, by all of them.


@dataclass(frozen=True)
class Coming:
    """A note still to come, with the approach that it must have by now."""

    head: Detection
    ago_ms: float = 0.0  # Since it was seen.
    backing: Backing = Backing()


class Remembered:
    def __init__(self, flashlight: bool = False):
        self._dark = flashlight
        self._joined = Joined()
        self._known: list[_Known] = []
        self._told: list[Told] = []
        self._pressed_ms = -np.inf  # The latest press that was looked at.

    def look(
        self, now_ms: float, heads: Sequence[Detection], stay_ms: float | None
    ) -> None:
        """Take in what a picture shows.

        With HD all pictures together tell more than the latest one, but with
        FL as well most of them show nothing.
        """
        if stay_ms is None:
            return
        told: list[Told] = []
        if stay_ms < QUICK_MS and not self._dark:
            told, new = self._joined.look(now_ms, heads, stay_ms)
            heads = [head for head in heads if not head.hidden] + new
        heads = [*heads, *(note.head for note in told)]
        dues = [now_ms + head.approach * stay_ms for head in heads]
        first = len(heads) - len(told)
        within = [SAME_PX] * first + [
            ONE_SPOT * note.head.radius for note in told
        ]
        found = self._recognised(
            heads, dues, within, max(SAME_MS, SAME_SHARE * stay_ms)
        )
        for h, head in enumerate(heads):
            known = found.get(h)
            if known is None:
                known = _Known(head, now_ms)
                self._known.append(known)
            if h < first:
                known.see(head, now_ms, dues[h])
            else:
                known.join(told[h - first], now_ms)
        self._known = [k for k in self._known if self._lasts(k, now_ms)]
        self._told = told

    def seen(
        self, now_ms: float, heads: Sequence[Detection], stay_ms: float | None
    ) -> list[Coming]:
        """The heads of the latest picture, with what the others say."""
        backed = {id(note.line): note for note in self._told}
        seen = []
        for head in heads:
            backing, note = Backing(), backed.get(id(head))
            if note and stay_ms:
                due_ms = now_ms + head.approach * stay_ms
                backing = Backing(note.backed, note.due_ms - due_ms)
            seen.append(Coming(head, backing=backing))
        return seen

    def _recognised(
        self,
        heads: Sequence[Detection],
        dues_ms: list[float],
        within_px: list[float],
        same_ms: float,
    ) -> dict[int, _Known]:
        """Which heads, by number, are of notes that are known already."""
        fits = sorted(
            (off, h, k)
            for k, known in enumerate(self._known)
            for h, head in enumerate(heads)
            if (off := abs(known.due_ms - dues_ms[h])) < same_ms
            and known.is_at(head.x, head.y, within_px[h])
        )
        found: dict[int, _Known] = {}
        taken: set[int] = set()
        for _, h, k in fits:
            if h not in found and k not in taken:
                taken.add(k)
                found[h] = self._known[k]
        return found

    def missed(
        self, now_ms: float, late: Iterable[Detection], stay_ms: float | None
    ) -> list[Detection]:
        """The ends of sliders that were never seen while they had heads.

        All others are counted down, which is far better than what their
        bodies tell. Of those it is also known which end is the head.
        """
        if stay_ms is None:
            return []
        return [
            end
            for end in late
            if not any(
                known.may_be(end, now_ms + end.approach * stay_ms)
                for known in self._known
            )
        ]

    def _lasts(self, known: _Known, now_ms: float) -> bool:
        if known.due_ms < now_ms - TOO_LATE_MS:
            return False
        if known.joined_ms is not None:
            return known.joined_ms == now_ms
        faded = known.head.hidden and known.head.approach < FADES_BELOW
        return self._dark or faded or now_ms - known.seen_ms < BLINK_MS

    def press(self, presses: Iterable[Pressed], radius: float) -> None:
        """Each press hits the earliest note under the cursor."""
        for press in presses:
            if press.at_ms <= self._pressed_ms:
                continue
            self._pressed_ms = press.at_ms
            spot = press.spot
            under = [
                known
                for known in self._known
                if not known.hit
                and known.is_at(spot.real, spot.imag, radius)
                and -TOO_LATE_MS < known.due_ms - press.at_ms < TOO_EARLY_MS
            ]
            if under:
                min(under, key=lambda known: known.due_ms).hit = True

    def gone(self, now_ms: float, stay_ms: float | None) -> list[Coming]:
        """What is still to come, but not in the latest picture."""
        if stay_ms is None:
            return []
        return [
            Coming(
                replace(
                    known.head, approach=(known.due_ms - now_ms) / stay_ms
                ),
                now_ms - known.seen_ms,
                Backing(known.backed),
            )
            for known in self._known
            if not known.hit
            and known.seen_ms < now_ms
            and known.sure
            and known.due_ms > now_ms - OVERDUE_MS
        ]
