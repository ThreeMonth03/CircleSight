"""What the player did itself: its way and its presses, as carried out."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from osu_vision.control.command import Command, Schedule
from osu_vision.frame import CENTRE_X, CENTRE_Y

CENTRE = complex(CENTRE_X, CENTRE_Y)
BACK_MS = (6, 12, 20, 30, 45, 65, 90, 120)  # Where the cursor was then.
PRESSES = 6  # So many of the latest are told.
PRESS_FACTS = 4
LONG_AGO_MS = 1000.0
UNIT = 32.0  # Of distances and of the wait, to bring them near one.
RADIUS_UNIT_PX = 28
USUAL_STAY_MS = 600.0
FACTS = 8 + 2 * len(BACK_MS) + PRESS_FACTS * PRESSES + 1 + 2
# Columns. Of the places, across and down take turns.
PLACE, VELOCITY = slice(1, 3), slice(3, 5)
BACK = slice(8, 8 + 2 * len(BACK_MS))
FIRST_PRESS = BACK.stop  # Each: how long ago, across, down, whether any.
FLASHLIGHT = FIRST_PRESS + PRESS_FACTS * PRESSES
STAY = slice(FLASHLIGHT + 1, FACTS)  # Of notes on the screen; whether known.
KEPT_MS = 400
STILL_MS = 13  # The latest moments that speed and acceleration come from.


@dataclass(frozen=True)
class Pressed:
    at_ms: int
    spot: complex


@dataclass(frozen=True)
class View:
    """What the player knows at a picture besides the notes."""

    captured_ms: float
    begin_ms: int  # From here on, the hands can still be told what to do.
    spinning: bool
    radius: float
    stay_ms: float | None = None  # Of notes on the screen, once known.


class Journal:
    """Every command that became final, one per millisecond."""

    def __init__(self, flashlight: bool = False):
        self.flashlight = flashlight  # As the operator announced it.
        self.presses: deque[Pressed] = deque(maxlen=PRESSES)
        self.count, self.held = 0, False
        self._path: deque[complex] = deque([CENTRE], maxlen=KEPT_MS)
        self._next: int | None = None
        self._plan: Schedule | None = None

    @property
    def position(self) -> complex:
        return self._path[-1]

    def promise(self, plan: Schedule) -> None:
        """This is followed from its first command on."""
        self._plan = plan

    def settle(self, begin_ms: int) -> tuple[int, list[Pressed]]:
        """All before `begin_ms` is final now, as in the latest plan.

        Returns the first moment that is still open, which is later if that
        is already final, and the presses that became final.
        """
        if self._next is None:
            self._next = begin_ms
            self._path.append(CENTRE)
        begin_ms = max(begin_ms, self._next)
        fresh = []
        for tick in range(self._next, begin_ms):
            command = self._planned(tick)
            if command is not None:
                self._path.append(complex(command.x, command.y))
                if command.pressed and command.press != self.count:
                    self.count = command.press
                    fresh.append(Pressed(tick, self.position))
            else:
                self._path.append(self.position)
            self.held = command is not None and command.pressed
        self.presses.extend(fresh)
        self._next = begin_ms
        return begin_ms, fresh

    def _planned(self, tick: int) -> Command | None:
        if self._plan is None:
            return None
        at = tick - self._plan.from_ms
        commands = self._plan.commands
        return commands[at] if 0 <= at < len(commands) else None

    def motion(self) -> tuple[complex, complex, complex]:
        """Position, velocity and acceleration of the cursor."""
        spots = list(self._path)[-STILL_MS:]
        here = spots[-1]
        if len(spots) < 4:
            return here, 0j, 0j
        velocity = here - spots[-2]
        if len(spots) <= 6:
            return here, velocity, 0j
        half = len(spots) // 2
        lately = (here - spots[-1 - half]) / half
        before = (spots[-1 - half] - spots[0]) / (len(spots) - 1 - half)
        return here, velocity, (lately - before) / half

    def facts(self, view: View) -> np.ndarray:
        """The row that the player reads about itself, [FACTS]."""
        here, velocity, _ = self.motion()
        row = [
            (view.begin_ms - view.captured_ms) / UNIT,
            here.real,
            here.imag,
            velocity.real,
            velocity.imag,
            self.held,
            view.spinning,
            view.radius / RADIUS_UNIT_PX,
        ]
        path = self._path
        for back in BACK_MS:
            then = path[-1 - back] if len(path) > back else path[0]
            row += [(then - here).real / UNIT, (then - here).imag / UNIT]
        latest = list(self.presses)[::-1]
        for press in latest:
            ago = min(float(view.begin_ms - press.at_ms), LONG_AGO_MS)
            off = (press.spot - here) / UNIT
            row += [ago, off.real, off.imag, 1.0]
        row += [LONG_AGO_MS, 0.0, 0.0, 0.0] * (PRESSES - len(latest))
        stay = view.stay_ms or USUAL_STAY_MS
        row += [self.flashlight, np.log(stay / USUAL_STAY_MS)]
        return np.array([*row, view.stay_ms is not None], np.float32)
