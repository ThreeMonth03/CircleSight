"""Tell the delay between a key press and what the picture shows of it.

A note leaves the screen when it is hit. So the first picture without it was
taken at least one delay after the press, and the last picture with it at most
one. No single press tells more than the gap between two pictures, but a few
dozen agree on one delay. It covers the mouse and keyboard, the game, the
screen and the capture, which is exactly how early the keys must be pressed.

A note that is hit flashes before it goes, and is still read meanwhile. That
is no part of the delay.

Neither is all of the wait for a slow picture. On a busy computer the pictures
come further apart and some are old, so every note seems to go late. But the
rings in the pictures between still tell when the next note is due, and the
keys are as fast as ever.

What is left is good to a few milliseconds and wanders with the map, while the
delay of a computer hardly changes. So the lead only follows an echo that is
far away from it: on another computer, not on a busier map.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Protocol

import numpy as np

LEAD_STEP_MS = 0.05  # Per picture, so that no rhythm breaks.
# How much later than the keys need a note is gone from the pictures. The game
# shows the middle of all hit errors after a play, and in six plays this much
# made the echo agree with it.
FLASH_MS = 12.0
# The lead stays where it is unless the echo is further away than this, and
# then goes on until they agree. In 25 real plays on one computer the echo was
# up to 14 ms off for a while. With a limit of 10 ms it led three of them
# astray, once so far that every note was hit late.
FAR_MS, AGREED_MS = 15.0, 0.5
# How much later notes seem to go for each millisecond that the pictures are
# further apart than usual, beyond what the keys must make up for. Nine real
# plays gave 1.30 to 1.45, against the steady clock of their songs.
USUAL_GAP_MS, LATE_PER_MS = 16.5, 1.4
GAPS = 100  # The latest ones that tell how far apart the pictures are.
PAUSE_MS = 100.0  # Longer than this, nobody was looking.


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
        self._seen_ms = -np.inf  # When the latest picture was taken.
        self._gaps_ms: deque[float] = deque(maxlen=GAPS)

    def pressed(self, note: Shown, at_ms: float) -> None:
        """A key went down for this note, which nothing else covers."""
        self._open.append(_Case(note, at_ms))

    def look(self, now_ms: float) -> None:
        """Take in which notes the picture taken at `now_ms` still shows."""
        limits = self.listening
        if now_ms - self._seen_ms < PAUSE_MS:
            self._gaps_ms.append(now_ms - self._seen_ms)
        self._seen_ms = now_ms
        waiting = []
        for case in self._open:
            since = now_ms - case.at_ms
            if since > 0 and case.note.last_seen_ms == now_ms:
                case.shown_ms, case.gone_ms = since, None
            elif since > 0 and case.gone_ms is None:
                case.gone_ms = since
            gone = case.gone_ms
            if gone is not None and since - gone > limits.gone_ms:
                late = self._late_ms()
                self._closed.append((case.shown_ms - late, gone - late))
                self._measure()
            elif since < limits.longest_ms:
                waiting.append(case)
        self._open = waiting

    def _late_ms(self) -> float:
        """How much of the wait is only that the pictures come slowly."""
        gaps = self._gaps_ms
        gap = sum(gaps) / len(gaps) if gaps else 0.0
        return LATE_PER_MS * max(0.0, gap - USUAL_GAP_MS)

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
        self._moves = False
        self._echo = Echo()

    def pressed(self, note: Shown, at_ms: float) -> None:
        """A key went down for this note, which nothing else covers."""
        self._echo.pressed(note, at_ms)

    def look(self, now_ms: float) -> None:
        """Take in which notes the picture taken at `now_ms` still shows."""
        self._echo.look(now_ms)
        delay_ms = self._echo.delay_ms
        if not self._finds or delay_ms is None:
            return
        away = delay_ms + self._shift_ms - self.ms
        self._moves = abs(away) > (AGREED_MS if self._moves else FAR_MS)
        if self._moves:
            self.ms += min(max(away, -LEAD_STEP_MS), LEAD_STEP_MS)

    def rehearsal(self) -> Lead:
        """The same lead for a while, whatever is pressed."""
        return Lead(self.ms)
