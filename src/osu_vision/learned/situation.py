"""One game as its player knows it: what it saw and what it did."""

from __future__ import annotations

import numpy as np

from osu_vision.learned.journal import Journal, View
from osu_vision.learned.notes import note_table
from osu_vision.perception.perception import Reading

USUAL_RADIUS_PX = 18.0
RADIUS_SHARE = 0.1  # Of every new picture in the radius.


class Situation:
    def __init__(self, flashlight: bool = False):
        self.journal = Journal(flashlight)
        self.radius = USUAL_RADIUS_PX

    def read(
        self, captured_ms: float, begin_ms: int, reading: Reading
    ) -> tuple[np.ndarray, np.ndarray]:
        """The two tables that the player reads at this picture.

        The journal must be settled until `begin_ms`.
        """
        if reading.heads:
            middle = float(np.median([head.radius for head in reading.heads]))
            self.radius += (middle - self.radius) * RADIUS_SHARE
        view = View(captured_ms, begin_ms, reading.spinning, self.radius)
        table = note_table(reading.heads, reading.balls)
        return table, self.journal.facts(view)
