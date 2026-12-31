"""What one picture showed, as the table of numbers that the player reads."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import zip_longest

import numpy as np

from osu_vision.learned.remembered import Gone
from osu_vision.perception.reading import Detection, Way

HEADS, BALLS = 12, 8  # The most that are told: the soonest, the surest.
NEAR_DOTS = 4  # Told of each slider: those closest to its head or ball.
# Units that bring usual values near one.
WAY_UNIT_PX, LENGTH_UNIT_PX, RADIUS_UNIT_PX = 64, 128, 28
ALONG_PX = (16, 40, 90)  # Where the way of a slider is told.
APPROACHES = (-0.2, 1.3)
LEAST_DOUBT = 1e-3
MOST_TURNS = 4
# Columns.
PLACE, APPROACH, HIDDEN = slice(1, 3), 3, 6
WAY_POINTS = slice(9, 17)  # Across and down in turn.
# Seconds until it is due, or until a ball is at the end of its way. It is 0
# while nobody knows.
LEFT = 20
LIGHT = slice(21, 24)
DOTS = slice(LIGHT.stop, LIGHT.stop + 2 * NEAR_DOTS)  # As the way points.
# After the places of the dots comes how many there are.
AGO = DOTS.stop + NEAR_DOTS  # Seconds since the note was seen: 0 if it is.
FACTS = AGO + 1  # About each note. The first tells whether there is one.


def note_table(
    heads: Sequence[Detection],
    balls: Sequence[Detection],
    stay_ms: float | None = None,
    dots: Sequence[complex] = (),
    gone: Sequence[Gone] = (),
    running_ms: Sequence[float | None] = (),
) -> np.ndarray:
    """One row per note, [HEADS + BALLS, FACTS].

    `stay_ms` is how long notes stay on the screen, once that is known. Those
    that are `gone` from sight stand among the others. `running_ms` tells of
    each ball how long it still goes on.
    """
    table = np.zeros((HEADS + BALLS, FACTS), np.float32)
    coming = [(head, 0.0) for head in heads]
    coming += [(note.head, note.ago_ms) for note in gone]
    soonest = sorted(coming, key=lambda note: note[0].approach)[:HEADS]
    lasting = zip_longest(balls, running_ms)
    surest = sorted(lasting, key=lambda ball: -ball[0].score)[:BALLS]
    for row, (head, ago_ms) in enumerate(soonest):
        approach = float(np.clip(head.approach, *APPROACHES))
        left = approach * (stay_ms or 0.0) / 1000
        table[row, : DOTS.start] = _facts(head, approach, head.is_slider, left)
        table[row, AGO] = ago_ms / 1000
        if head.is_slider:
            table[row, DOTS.start : AGO] = _near(head, dots)
    for row, (ball, left_ms) in enumerate(surest, HEADS):
        left = (left_ms or 0.0) / 1000
        table[row, : DOTS.start] = _facts(ball, 0.0, True, left)
        table[row, DOTS.start : AGO] = _near(ball, dots)
    return table


def _facts(
    note: Detection, approach: float, slides: bool, left: float = 0.0
) -> list[float]:
    return [
        1.0,
        note.x,
        note.y,
        approach,
        float(np.log(max(note.doubt, LEAST_DOUBT))) / 4,
        note.score,
        note.hidden,
        slides,
        note.radius / RADIUS_UNIT_PX,
        *_way(note.way),
        left,
        *note.light,
    ]


def _near(note: Detection, dots: Sequence[complex]) -> np.ndarray:
    """Where the closest dots are from here, then which of them there are."""
    away = np.array(dots, np.complex128) - complex(note.x, note.y)
    away = away[np.argsort(np.abs(away))][:NEAR_DOTS]
    facts = np.zeros(AGO - DOTS.start)
    places = np.stack([away.real, away.imag], 1).ravel() / WAY_UNIT_PX
    facts[: len(places)] = places
    facts[2 * NEAR_DOTS :][: len(away)] = 1
    return facts


def _way(way: Way | None) -> list[float]:
    """Three points along it, its end, its length, its turns; how sure."""
    if way is None or not way.steps:
        return [0.0] * (LEFT - WAY_POINTS.start)
    points = np.array([0j, *way.steps], np.complex128)
    along = np.append(0.0, np.cumsum(np.abs(np.diff(points))))
    across = [np.interp(at, along, points.real) for at in ALONG_PX]
    down = [np.interp(at, along, points.imag) for at in ALONG_PX]
    across.append(points[-1].real)
    down.append(points[-1].imag)
    return [
        *(np.stack([across, down], 1).ravel() / WAY_UNIT_PX),
        along[-1] / LENGTH_UNIT_PX,
        float(np.clip(way.turns, -MOST_TURNS, MOST_TURNS)) / MOST_TURNS,
        1.0 + way.whole,
    ]
