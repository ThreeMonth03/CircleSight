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
from osu_vision.learned.answer import (
    beside_the_middle,
    carry_out,
    go_round,
    keep_still,
    press_ms,
)
from osu_vision.learned.curtain import Curtain
from osu_vision.learned.journal import Pressed
from osu_vision.learned.mind import Thinker
from osu_vision.learned.notes import CERTAIN
from osu_vision.learned.situation import Situation
from osu_vision.perception.perception import Reading
from osu_vision.perception.reading import Detection

# It learned to play with this delay from the game to the picture. When it is
# longer, the picture is as old as one that was taken earlier.
TAUGHT_DELAY_MS = 17.0
SAME_PX = 5.0  # A note is seen this close to where it was.
SAME_APPROACH = 0.03  # And its ring grows no more than this, or it is another.
SPIN_ON_MS = 150.0  # After the last sight of a spinner.


@dataclass
class _Hit:
    """A note that was pressed, watched until it is gone."""

    spot: complex
    approach: float
    last_seen_ms: float = 0.0


def _spots(heads: list[Detection]) -> np.ndarray:
    return np.array([complex(head.x, head.y) for head in heads])


class LearnedPilot:
    """Everything it knows is what it saw and did."""

    def __init__(self, player: Thinker, lead: Lead, flashlight: bool = False):
        self._mind = player.begin()
        self._lead = lead
        self._situation = Situation(flashlight)
        self._curtain = Curtain()
        self._heads: list[Detection] = []
        self._hits: list[_Hit] = []
        self._saw_spinner = False
        self._spins_until = -math.inf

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
        journal = self._situation.journal
        begin, fresh = journal.settle(math.ceil(now_ms + reaction_ms))
        for press in fresh:
            self._watch(press)
        reading = look()
        if not self._curtain.look(now_ms, reading.heads):
            plan = Schedule(begin, keep_still(journal))
            journal.promise(plan)
            return plan
        self._take_in(now_ms, reading.heads)
        captured_ms = now_ms - (self._lead.ms - TAUGHT_DELAY_MS)
        table, own = self._situation.read(captured_ms, begin, reading)
        answer = self._mind(captured_ms, table, own)
        idle = press_ms(answer.press[0], 0) is None
        if self._spins(now_ms, reading) and idle:
            commands = go_round(begin, journal)
        else:
            # A note can be due that nobody sees any more: with Hidden it
            # fades, and the cursor covers it. The table still holds it.
            if idle and not table[:CERTAIN, 0].any():
                answer = beside_the_middle(answer, journal.position)
            commands = carry_out(answer, captured_ms, begin, journal)
        plan = Schedule(begin, commands)
        journal.promise(plan)
        return plan

    def _spins(self, now_ms: float, reading: Reading) -> bool:
        """Two pictures in a row show a spinner, or did a moment ago."""
        if reading.spinning and self._saw_spinner:
            self._spins_until = now_ms + SPIN_ON_MS
        self._saw_spinner = reading.spinning
        return now_ms < self._spins_until

    def _take_in(self, now_ms: float, heads: list[Detection]) -> None:
        self._heads = heads
        spots = _spots(heads)
        rings = np.array([head.approach for head in heads])
        for hit in self._hits:
            same = np.abs(spots - hit.spot) < SAME_PX
            if np.any(same & (rings <= hit.approach + SAME_APPROACH)):
                hit.last_seen_ms = now_ms
        self._hits = self._hits[-16:]
        self._lead.look(now_ms)

    def _watch(self, press: Pressed) -> None:
        """Learn the delay from notes that stand alone.

        With Hidden they vanish by themselves, which tells nothing.
        """
        if not self._heads:
            return
        radius = self._situation.radius
        gaps = np.abs(_spots(self._heads) - press.spot)
        near = [
            head
            for head, gap in zip(self._heads, gaps, strict=True)
            if gap < 2 * radius
        ]
        if len(near) == 1 and gaps.min() < radius and not near[0].hidden:
            hit = _Hit(complex(near[0].x, near[0].y), near[0].approach)
            self._hits.append(hit)
            self._lead.pressed(hit, press.at_ms)
