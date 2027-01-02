"""Turn what the player answers into what the hands do."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from osu_vision.control.command import Command
from osu_vision.control.motion import Motion
from osu_vision.learned.journal import CENTRE, Journal

LENGTH_MS = 64  # Of a plan: longer than nearly every gap between pictures.
KNOT_MS, KNOTS = 8, 8  # The way is told at every eighth millisecond.
PATH_UNIT_PX = 16.0
FARTHEST_MS = 200  # Presses are told up to this long after the picture.
BIN_MS = 2
BINS = FARTHEST_MS // BIN_MS + 1  # The last one means: not that soon.
NOTED = 6  # The next presses that are told, for four of them in one plan.
SMOOTH_MS = 7
APART_MS = 10  # At least, between two presses: 1000 BPM asks for 15.
CLEAR_MS = (
    45  # Without a press of its own, no key goes down so shortly before.
)


BESIDE_PX = 20.0  # The cursor and its glow reach about half as far.


@dataclass(frozen=True)
class Answer:
    path: np.ndarray  # [KNOTS, 2], from where the cursor is.
    press: np.ndarray  # [presses, BINS], log odds. Older players told two.
    keys: np.ndarray  # [KNOTS], log odds that a key should be down.


def press_ms(odds: np.ndarray, earliest: float) -> float | None:
    """The likeliest time after the picture, or None if not that soon."""
    chances = np.exp(odds - odds.max())
    chances /= chances.sum()
    if chances[-1] > 0.5:
        return None
    soon = chances[:-1]
    peak = int(np.convolve(soon, np.ones(5), "same").argmax())
    near = slice(max(0, peak - 4), peak + 5)
    times = np.arange(len(soon)) * BIN_MS
    middle = float((soon[near] * times[near]).sum() / soon[near].sum())
    return max(earliest, middle)


def _press_ticks(press: np.ndarray, waited: float) -> list[int]:
    """Ticks of the plan, which begins `waited` ms after the picture."""
    ticks: list[int] = []
    earliest = waited
    for odds in press:
        time = press_ms(odds, earliest)
        if time is None:
            break
        ticks.append(round(time - waited))
        earliest = time + APART_MS
    return ticks


def _way(path: np.ndarray, here: complex) -> list[complex]:
    """A smooth way through the knots, one point per millisecond."""
    steps = (path[:, 0] + 1j * path[:, 1]) * PATH_UNIT_PX
    knots = np.append(0j, steps) + here
    at = np.arange(KNOTS + 1) * KNOT_MS
    ticks = np.arange(LENGTH_MS + 2 * KNOT_MS + 1)
    way = np.interp(ticks, at, knots.real) + 1j * np.interp(
        ticks, at, knots.imag
    )
    beyond = np.maximum(ticks - at[-1], 0)
    way = way + (knots[-1] - knots[-2]) / KNOT_MS * beyond
    padded = np.pad(way, SMOOTH_MS // 2, "edge")
    smooth = np.convolve(padded, np.ones(SMOOTH_MS) / SMOOTH_MS, "valid")
    return smooth.tolist()  # Single numbers of NumPy are slow to work with.


class _Fingers:
    """Decides for every tick whether a key is down.

    Once down it stays so until the other key takes over at the next press.
    Letting go wins nothing, and loses a slider that is not over yet.
    """

    def __init__(self, keys: np.ndarray, due: list[int], journal: Journal):
        self._wanted = keys > 0
        self._due = due
        self.count, self.down = journal.count, journal.held

    def move(self, tick: int) -> None:
        if self._due and tick >= self._due[0]:
            self._due.pop(0)
            self.count += 1
            self.down = True
        elif not self.down:
            self.down = self._goes_down(tick)

    def _goes_down(self, tick: int) -> bool:
        """Without a press of its own; it must not hit a note early."""
        knot = min(tick // KNOT_MS, KNOTS - 1)
        clear = not self._due or self._due[0] - tick >= CLEAR_MS
        return (
            knot > 0
            and bool(self._wanted[knot - 1 : knot + 1].all())
            and clear
        )


def beside_the_middle(answer: Answer, here: complex) -> Answer:
    """The same way, but round the spot where a spinner may show up.

    With Hidden, all there is to see of a spinner is a dot in the middle. A
    cursor that waits there covers it, so it would never begin to turn.
    """
    steps = (answer.path[:, 0] + 1j * answer.path[:, 1]) * PATH_UNIT_PX
    away = here + steps - CENTRE
    far = np.abs(away)
    direction = np.where(far > 0, away / np.where(far > 0, far, 1), 1)
    steps = direction * np.maximum(far, BESIDE_PX) + CENTRE - here
    path = np.stack([steps.real, steps.imag], axis=1) / PATH_UNIT_PX
    return replace(answer, path=path)


def _hand(journal: Journal) -> Motion:
    """The cursor as it will move when the plan begins."""
    here, velocity, acceleration = journal.motion()
    motion = Motion(here)
    motion.velocity, motion.acceleration = velocity, acceleration
    return motion


def keep_still(journal: Journal) -> list[Command]:
    spot = journal.position
    return [Command(spot.real, spot.imag, False, journal.count)] * LENGTH_MS


def go_round(begin_ms: int, journal: Journal) -> list[Command]:
    """Turn a spinner. This needs no judgement, so nothing is learned."""
    motion, commands = _hand(journal), []
    for tick in range(begin_ms, begin_ms + LENGTH_MS):
        motion.turn(tick, 1.0)
        spot = motion.position
        commands.append(Command(spot.real, spot.imag, True, journal.count))
    return commands


def carry_out(
    answer: Answer, captured_ms: float, begin_ms: int, journal: Journal
) -> list[Command]:
    """Commands from `begin_ms` on, within the limits of the hand."""
    motion = _hand(journal)
    way = _way(answer.path, motion.position)
    due = _press_ticks(answer.press, begin_ms - captured_ms)
    fingers = _Fingers(answer.keys, due, journal)
    commands = []
    for tick in range(LENGTH_MS):
        ahead = tick + KNOT_MS
        speed = (way[ahead + 1] - way[ahead - 1]) / 2
        motion.step(way[ahead], 1.0, float(KNOT_MS), speed)
        fingers.move(tick)
        spot = motion.position
        commands.append(
            Command(spot.real, spot.imag, fingers.down, fingers.count)
        )
    return commands
