"""Play with a learned player: a reading in, a schedule of commands out.

It takes the place of `control.pilot.Pilot`, which follows written rules.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from osu_vision.control.command import Schedule
from osu_vision.control.echo import Lead
from osu_vision.learned.answer import carry_out
from osu_vision.learned.journal import Journal, Pressed, View
from osu_vision.learned.mind import Thinker
from osu_vision.learned.notes import note_table
from osu_vision.perception.perception import Reading
from osu_vision.perception.reading import Detection

# It learned to play with this delay from the game to the picture. When it is
# longer, the picture is as old as one that was taken earlier.
TAUGHT_DELAY_MS = 17.0
USUAL_RADIUS_PX = 18.0
RADIUS_SHARE = 0.1  # Of every new picture in the radius.
SAME_PX = 5.0  # A note is seen this close to where it was.


@dataclass
class _Hit:
    """A note that was pressed, watched until it is gone."""

    spot: complex
    last_seen_ms: float


def _spots(heads: list[Detection]) -> np.ndarray:
    return np.array([complex(head.x, head.y) for head in heads])


class LearnedPilot:
    """Everything it knows is what it saw and did."""

    def __init__(self, player: Thinker, lead: Lead, flashlight: bool = False):
        self._mind = player.begin()
        self._lead = lead
        self._journal = Journal(flashlight)
        self._radius = USUAL_RADIUS_PX
        self._heads: list[Detection] = []
        self._hits: list[_Hit] = []

    @property
    def lead_ms(self) -> float:
        """How early it presses by now."""
        return self._lead.ms

    def plan(
        self, now_ms: float, look: Callable[[], Reading], reaction_ms: float
    ) -> Schedule:
        """Take in the frame captured at `now_ms` and plan from there.

        The schedule begins `reaction_ms` later and should arrive by then.
        """
        journal = self._journal
        begin, fresh = journal.settle(math.ceil(now_ms + reaction_ms))
        for press in fresh:
            self._watch(press)
        reading = look()
        self._take_in(now_ms, reading.heads)
        captured_ms = now_ms - (self._lead.ms - TAUGHT_DELAY_MS)
        view = View(captured_ms, begin, reading.spinning, self._radius)
        table = note_table(reading.heads, reading.balls)
        answer = self._mind(captured_ms, table, journal.facts(view))
        plan = Schedule(begin, carry_out(answer, captured_ms, begin, journal))
        journal.promise(plan)
        return plan

    def _take_in(self, now_ms: float, heads: list[Detection]) -> None:
        self._heads = heads
        if heads:
            middle = float(np.median([head.radius for head in heads]))
            self._radius += (middle - self._radius) * RADIUS_SHARE
            spots = _spots(heads)
            for hit in self._hits:
                if np.abs(spots - hit.spot).min() < SAME_PX:
                    hit.last_seen_ms = now_ms
        self._hits = self._hits[-16:]
        self._lead.look(now_ms)

    def _watch(self, press: Pressed) -> None:
        """Learn the delay from notes that stand alone.

        With Hidden they vanish by themselves, which tells nothing.
        """
        if not self._heads:
            return
        gaps = np.abs(_spots(self._heads) - press.spot)
        near = [
            head
            for head, gap in zip(self._heads, gaps, strict=True)
            if gap < 2 * self._radius
        ]
        if len(near) == 1 and gaps.min() < self._radius and not near[0].hidden:
            hit = _Hit(complex(near[0].x, near[0].y), 0.0)
            self._hits.append(hit)
            self._lead.pressed(hit, press.at_ms)
