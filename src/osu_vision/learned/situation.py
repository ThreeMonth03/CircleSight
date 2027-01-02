"""One game as its player knows it: what it saw and what it did."""

from __future__ import annotations

import numpy as np

from osu_vision.learned.journal import Journal, View
from osu_vision.learned.notes import note_table
from osu_vision.learned.remembered import Remembered
from osu_vision.perception.pace import Pace
from osu_vision.perception.perception import Reading
from osu_vision.perception.rolling import Rollings

USUAL_RADIUS_PX = 18.0
RADIUS_SHARE = 0.1  # Of every new picture in the radius.


class Situation:
    def __init__(self, flashlight: bool = False):
        self.journal = Journal(flashlight)
        self.radius = USUAL_RADIUS_PX
        self.pace = Pace()
        self.rollings = Rollings()
        self.remembered = Remembered(flashlight)

    def read(
        self, captured_ms: float, begin_ms: int, reading: Reading
    ) -> tuple[np.ndarray, np.ndarray]:
        """The two tables that the player reads at this picture.

        The journal must be settled until `begin_ms`.
        """
        if reading.heads:
            middle = float(np.median([head.radius for head in reading.heads]))
            self.radius += (middle - self.radius) * RADIUS_SHARE
        self.pace.add(captured_ms, reading.heads, reading.balls)
        stay_ms = self.pace.ms
        view = View(
            captured_ms, begin_ms, reading.spinning, self.radius, stay_ms
        )
        self.remembered.look(captured_ms, reading.heads, stay_ms)
        self.remembered.press(self.journal.presses, self.radius)
        missed = self.remembered.missed(captured_ms, reading.late, stay_ms)
        heads = [*reading.heads, *missed]
        table = note_table(
            [
                *self.remembered.seen(captured_ms, heads, stay_ms),
                *self.remembered.gone(captured_ms, stay_ms),
            ],
            reading.balls,
            stay_ms,
            reading.dots,
            self.rollings.look(captured_ms, reading.balls),
            reading.unsure,
        )
        return table, self.journal.facts(view)
