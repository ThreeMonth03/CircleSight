"""Tell the delay between a key press and what the picture shows of it.

A note leaves the screen when it is hit. So the first picture without it was
taken at least one delay after the press, and the last picture with it at most
one. No single press tells more than the gap between two pictures, but a few
dozen agree on one delay. It covers the mouse and keyboard, the game, the
screen and the capture, which is exactly how early the keys must be pressed.

A note that is hit flashes before it goes, and is still read meanwhile. That
is no part of the delay.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Protocol

import numpy as np

LEAD_STEP_MS = 0.05  # Per picture, so that no rhythm breaks.
# How long a note is read after it was hit. Auto hits exactly on time, and in
# four recordings of it the notes went 4.7 to 8.1 ms later.
FLASH_MS = 7.0


class Shown(Protocol):
    """A note, and the time of the latest picture that shows it."""

    @property
    def last_seen_ms(self) -> float: ...


@dataclass(frozen=True)
class Listening:
    fewest: int = 25  # Presses until the delay counts as known.
    most: int = 100  # Older ones are forgotten.
    gone_ms: float = 60.0  # Out of sight for this long: it was hit.
    longest_ms: float = 250.0  # Still there after this: it was not.
    delays_ms: tuple[int, int] = (3, 50)  # Anything else is a mistake.
    worst_ms: float = 15.0  # A mistake counts no more than being this far off.


@dataclass
class _Case:
    note: Shown
    at_ms: float
    shown_ms: float = 0.0  # The last picture with the note, after the press.
    gone_ms: float | None = None  # And the first one without it.


class Echo:
    def __init__(self, listening: Listening | None = None):
        self.listening = listening or Listening()
        self.delay_ms: float | None = None
        self._open: list[_Case] = []
        self._closed: deque[tuple[float, float]] = deque(
            maxlen=self.listening.most
        )

    def pressed(self, note: Shown, at_ms: float) -> None:
        """A key went down for this note, which nothing else covers."""
        self._open.append(_Case(note, at_ms))

    def look(self, now_ms: float) -> None:
        """Take in which notes the picture taken at `now_ms` still shows."""
        limits = self.listening
        waiting = []
        for case in self._open:
            since = now_ms - case.at_ms
            if since > 0 and case.note.last_seen_ms == now_ms:
                case.shown_ms, case.gone_ms = since, None
            elif since > 0 and case.gone_ms is None:
                case.gone_ms = since
            gone = case.gone_ms
            if gone is not None and since - gone > limits.gone_ms:
                self._closed.append((case.shown_ms, gone))
                self._measure()
            elif since < limits.longest_ms:
                waiting.append(case)
        self._open = waiting

    def _measure(self) -> None:
        """The delay that the pictures contradict least."""
        if len(self._closed) < self.listening.fewest:
            return
        first, last = self.listening.delays_ms
        delays = np.arange(first, last + 1)[:, None]
        shown, gone = np.array(self._closed).T - FLASH_MS
        off = np.maximum(shown - delays, 0) + np.maximum(delays - gone, 0)
        against = np.minimum(off, self.listening.worst_ms).sum(1)
        self.delay_ms = float(delays[against == against.min()].mean())


class Lead:
    """How early to press: as it was given, or as the echo tells."""

    def __init__(
        self,
        begins_ms: float = 0.0,
        finds: bool = False,
        shift_ms: float = 0.0,  # Stay this far away from what it finds.
    ):
        self.ms = begins_ms
        self._finds, self._shift_ms = finds, shift_ms
        self._echo = Echo()

    def pressed(self, note: Shown, at_ms: float) -> None:
        """A key went down for this note, which nothing else covers."""
        self._echo.pressed(note, at_ms)

    def look(self, now_ms: float) -> None:
        """Take in which notes the picture taken at `now_ms` still shows."""
        self._echo.look(now_ms)
        delay_ms = self._echo.delay_ms
        if self._finds and delay_ms is not None:
            away = delay_ms + self._shift_ms - self.ms
            self.ms += min(max(away, -LEAD_STEP_MS), LEAD_STEP_MS)

    def rehearsal(self) -> Lead:
        """The same lead for a while, whatever is pressed."""
        return Lead(self.ms)
