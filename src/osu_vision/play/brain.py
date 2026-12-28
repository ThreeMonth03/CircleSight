"""The playing half that thinks: a frame in, a schedule of commands out."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from osu_vision.control.command import Schedule
from osu_vision.control.controller import Controller, Timing
from osu_vision.control.echo import Lead
from osu_vision.control.pilot import Pilot
from osu_vision.learned.mind import Thinker
from osu_vision.learned.pilot import LearnedPilot
from osu_vision.perception.perception import FLASHLIGHT, Eyes, Perception
from osu_vision.play.remembered import Delay
from osu_vision.play.script import write_schedule
from osu_vision.transport.protocol import Shot

# For handing the answer over, on top of the time it took to think.
SPARE_MS = 3.0


@dataclass(frozen=True)
class Setup:
    """What the operator knows and the pixels do not tell."""

    flashlight: bool = False
    # Press this early to make up for the delay, at first or for good.
    lead_ms: float = 0.0
    finds_lead: bool = False
    shift_ms: float = 0.0  # What the operator wants on top of the delay.

    @classmethod
    def with_lead(
        cls, given_ms: float | None, flashlight: bool, delay: Delay
    ) -> Setup:
        """A lead that somebody gives stays as it is; any other adapts."""
        if given_ms is not None:
            return cls(flashlight, given_ms)
        lead_ms = delay.found_ms + delay.shift_ms
        return cls(flashlight, lead_ms, True, delay.shift_ms)


class Player(Protocol):
    """Whoever decides what the hands do next."""

    @property
    def lead_ms(self) -> float: ...

    def plan(
        self, now_ms: float, look: Callable[[], Any], reaction_ms: float
    ) -> Schedule: ...


def seat(
    perception: Perception, setup: Setup, learned: Thinker | None
) -> tuple[Player, Callable[[np.ndarray, float], Any]]:
    """The player, and what it wants to know about a picture.

    Without a learned one, written rules play.
    """
    if learned:
        lead = Lead(setup.lead_ms, setup.finds_lead, setup.shift_ms)
        return LearnedPilot(learned, lead, setup.flashlight), perception.read
    timing = Timing(
        lead_ms=setup.lead_ms,
        finds_lead=setup.finds_lead,
        shift_ms=setup.shift_ms,
    )
    controller = Controller(timing, sweeps=setup.flashlight)
    return Pilot(controller), perception.look


class Pace:
    """How long thinking takes on this computer, learnt while playing.

    A plan that begins before it arrives disagrees with what the hands did
    meanwhile, so nearly every plan should arrive in time.
    """

    def __init__(self, guess_ms: float = 20.0):
        self._took_ms = deque([guess_ms], maxlen=90)

    def add(self, took_ms: float) -> None:
        self._took_ms.append(took_ms)

    @property
    def allowance_ms(self) -> float:
        return float(np.percentile(self._took_ms, 95)) + SPARE_MS


class Brain:
    """Answer each frame with what the hands should do next."""

    task = "schedule"

    def __init__(
        self,
        eyes: Eyes,
        setup: Setup | None = None,
        device: str = "",
        learned: Thinker | None = None,
    ):
        setup, self.device = setup or Setup(), device
        self.perception = Perception(
            eyes, tracking=FLASHLIGHT if setup.flashlight else None
        )
        self.pilot, self._look = seat(self.perception, setup, learned)
        self.pace = Pace()

    @property
    def lead_ms(self) -> float:
        """How early it presses by now."""
        return self.pilot.lead_ms

    def think(self, shot: Shot) -> Schedule:
        started_ns = time.perf_counter_ns()
        now, sounds = shot.captured_ns / 1e6, shot.sounds
        self.perception.listen(sounds["at_ns"] / 1e6, sounds["strength"])
        # Both durations are of one clock each; the clocks never meet.
        waited_ms = (shot.sent_ns - shot.captured_ns) / 1e6
        schedule = self.pilot.plan(
            now,
            lambda: self._look(shot.frame, now),
            waited_ms + self.pace.allowance_ms,
        )
        self.pace.add((time.perf_counter_ns() - started_ns) / 1e6)
        return schedule

    def predict(self, shot: Shot) -> dict:
        """The same as the plain data of a reply."""
        return write_schedule(self.think(shot))
