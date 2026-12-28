"""A SIMULATED game with a player in front of it, millisecond by millisecond.

Pictures arrive unevenly and late, and so do the commands, as in a real play.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from osu_vision.control.command import Command, Schedule
from osu_vision.frame import CENTRE_X, CENTRE_Y
from osu_vision.play.performer import Performer
from osu_vision.simulation.game import Game

CLOCK_MS = 10_000.0  # Capture clocks do not start at the chart's zero.
BEFORE_MS, AFTER_MS = 300, 400  # Before the first note shows; after the last.


@dataclass(frozen=True)
class Delays:
    """Between the game and the player.

    As measured in the first real plays, on an i7-13700K without its GPU.
    """

    fps: float = 45.0
    jitter_ms: float = 4.0
    screen_ms: float = 17.0  # What a captured frame shows is this old,
    # and older by chance, mostly little and seldom much: this is the mean.
    # Measured from the rings in recordings: 8.5 where the game leaves little
    # of the computer to the player, 4 where it leaves enough.
    screen_more_ms: float = 0.0
    wait_ms: float = 22.0  # It waits up to this long for its turn.
    think_ms: float = 17.0
    think_jitter_ms: float = 2.0


# As in the real plays of 2026-12-28, where the game left little of the
# computer to the player. With these, simulated plays of the same maps scored
# within about a point of the real ones on four of five.
BUSY = Delays(
    fps=43.0,
    jitter_ms=8.0,
    screen_more_ms=8.5,
    wait_ms=28.0,
    think_ms=16.0,
    think_jitter_ms=5.0,
)


@dataclass(frozen=True)
class Moment:
    """When a picture was taken, and how soon an answer can be there."""

    now_ms: float  # By the clock of the game,
    captured_ms: float  # and by the one of the player.
    reaction_ms: float


class _Hands:
    """Hold the cursor and keys where the simulated game can see them."""

    def __init__(self):
        self.command = Command(CENTRE_X, CENTRE_Y, False, 0)

    def move(self, x: float, y: float) -> None:
        self.command = replace(self.command, x=x, y=y)

    def key(self, index: int, down: bool) -> None:
        self.command = replace(self.command, pressed=down, press=index)


def run(
    game: Game,
    delays: Delays,
    rng: np.random.Generator,
    decide: Callable[[Moment], Schedule],
    pressed: Callable[[float], None] | None = None,
) -> None:
    """Play to the end: `decide` answers every picture with a schedule.

    `pressed` hears of every press, by the clock of the game.
    """
    hands = _Hands()
    performer = Performer(hands)
    objects = game.chart.objects
    start = objects[0].start_ms - game.chart.preempt_ms - BEFORE_MS
    until = objects[-1].end_ms + AFTER_MS
    next_frame, pending, presses = start, deque(), 0
    arrival = captured = start + CLOCK_MS
    for now in np.arange(start, until, 1.0):
        if now >= next_frame:
            age = delays.screen_ms
            if delays.screen_more_ms:
                age += rng.exponential(delays.screen_more_ms)
            # Time stamps never go back, however old the picture is.
            captured = max(now + age + CLOCK_MS, captured + 1.0)
            waited = rng.uniform(0, delays.wait_ms)
            allowed = waited + delays.think_ms + 2 * delays.think_jitter_ms
            schedule = decide(Moment(now, captured, allowed))
            thought = rng.normal(delays.think_ms, delays.think_jitter_ms)
            arrival = max(arrival, captured + waited + thought)
            pending.append((arrival, schedule))
            gap = 1000 / delays.fps + rng.normal(0, delays.jitter_ms)
            next_frame += max(2.0, gap)
        while pending and pending[0][0] <= now + CLOCK_MS:
            performer.take(pending.popleft()[1])
        performer.act(now + CLOCK_MS)
        game.act(now, hands.command)
        if pressed and len(performer.late_ms) > presses:
            presses = len(performer.late_ms)
            pressed(now)
