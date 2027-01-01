"""Where the player lost notes, so that it can practise these places again.

Between one miss and a full combo lies a whole grade. But the last misses
come from rare moments, which charts drawn by chance hardly ever show again.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from itertools import groupby
from pathlib import Path

import numpy as np

from osu_vision.datasets.beatmap import Chart

# Only of games that are nearly clean. Where a tenth is lost the whole chart
# is too hard, and such games would crowd out all others.
MOST_LOST = 0.1
ONE_PLACE_MS = 1500.0  # Misses this close together have one cause.
AFTER_SLIP_MS = 1500.0  # These are the fault of the hands.
# What is practised with it. The player has to know how long notes stay.
BEFORE_MS, AFTER_MS = (4000.0, 9000.0), (3000.0, 5000.0)
SUFFIX = ".lost.json"


@dataclass(frozen=True)
class Place:
    """A moment of a game, which its seed draws again."""

    part: str  # Of the library.
    seed: tuple[int, ...]
    at_ms: float


def places_lost(
    chart: Chart, results: np.ndarray, slips_ms: Iterable[float] = ()
) -> list[float]:
    """When notes were lost, once for each run of misses."""
    lost = [
        obj.start_ms
        for obj, result in zip(chart.objects, results, strict=True)
        if result == 0
    ]
    if len(lost) > MOST_LOST * len(chart.objects):
        return []
    slips = list(slips_ms)
    places: list[float] = []
    last = -np.inf
    for at_ms in lost:
        slipped = any(0 <= at_ms - slip < AFTER_SLIP_MS for slip in slips)
        if at_ms - last > ONE_PLACE_MS and not slipped:
            places.append(at_ms)
        last = at_ms
    return places


def note_down(lessons: Path, places: list[Place]) -> None:
    """Keep the places beside the lessons that they come from."""
    text = json.dumps([asdict(place) for place in places])
    lessons.with_suffix(SUFFIX).write_text(text)


@lru_cache(maxsize=1)
def _games(folders: tuple[Path, ...]) -> list[list[Place]]:
    """The places of each game."""
    found = {
        Place(one["part"], tuple(one["seed"]), one["at_ms"])
        for folder in folders
        for path in sorted(folder.glob(f"*{SUFFIX}"))
        for one in json.loads(path.read_text())
    }
    ordered = sorted(found, key=lambda place: (place.seed, place.at_ms))
    return [list(game) for _, game in groupby(ordered, lambda p: p.seed)]


def draw_place(
    folders: tuple[Path, ...], rng: np.random.Generator
) -> Place | None:
    """Any game is as likely as any other, however much was lost in it."""
    games = _games(folders)
    if not games:
        return None
    game = games[rng.integers(len(games))]
    return game[rng.integers(len(game))]


def around(chart: Chart, at_ms: float, rng: np.random.Generator) -> Chart:
    """The part of a chart that leads there, and a little more."""
    first = at_ms - rng.uniform(*BEFORE_MS)
    last = at_ms + rng.uniform(*AFTER_MS)
    chosen = [obj for obj in chart.objects if first <= obj.start_ms <= last]
    return replace(chart, objects=chosen)
