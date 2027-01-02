"""What one picture showed, as the table of numbers that the player reads."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import zip_longest

import numpy as np

from osu_vision.learned.remembered import Coming
from osu_vision.perception.reading import Detection, Way

# The most that are told: the soonest, the surest, and the likeliest of those
# that may be no notes at all. They follow each other in the table.
HEADS, BALLS, UNSURE = 12, 8, 6
CERTAIN, KINDS = HEADS + BALLS, 3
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
# The share of the pictures that tell of it too, and by how many seconds they
# put it later than this one. Both are 0 if none does, or without HD.
BACKED, LATER = AGO + 1, AGO + 2
FACTS = LATER + 1  # About each note. The first tells whether there is one.


def kinds(rows: np.ndarray) -> np.ndarray:
    """What stands in these rows: 0 heads, 1 balls, 2 unsure ones."""
    return np.digitize(rows, (HEADS, CERTAIN))


def note_table(
    coming: Sequence[Coming],
    balls: Sequence[Detection],
    stay_ms: float | None = None,
    dots: Sequence[complex] = (),
    running_ms: Sequence[float | None] = (),
    unsure: Sequence[Detection] = (),
) -> np.ndarray:
    """One row per note, [CERTAIN + UNSURE, FACTS].

    `stay_ms` is how long notes stay on the screen, once that is known, and
    `running_ms` tells of each ball how long it still goes on.
    """
    table = np.zeros((CERTAIN + UNSURE, FACTS), np.float32)
    maybe = [Coming(head) for head in unsure[:UNSURE]]
    soonest = sorted(coming, key=lambda note: note.head.approach)[:HEADS]
    lasting = zip_longest(balls, running_ms)
    surest = sorted(lasting, key=lambda ball: -ball[0].score)[:BALLS]
    told = [*enumerate(soonest), *enumerate(maybe, CERTAIN)]
    for row, note in told:
        head = note.head
        approach = float(np.clip(head.approach, *APPROACHES))
        left = approach * (stay_ms or 0.0) / 1000
        table[row, : DOTS.start] = _facts(head, approach, head.is_slider, left)
        table[row, AGO] = note.ago_ms / 1000
        table[row, BACKED] = note.backing.share
        table[row, LATER] = note.backing.later_ms / 1000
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
