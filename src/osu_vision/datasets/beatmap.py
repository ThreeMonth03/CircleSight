"""Offline osu!standard chart parsing for labels and synthetic layouts.

Never import this from the live inference path: policies receive pixels only.
Times are beatmap milliseconds; positions are osu! pixels (512x384).
Stacked notes are moved separately, by `osu_vision.datasets.stacking`.
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

import numpy as np

CIRCLE, SLIDER, SPINNER = 0, 1, 2
# The game holds values outside of these to the nearest one. Some maps write
# such values on purpose.
BEAT_MS = 6.0, 60_000.0
SLIDER_MULTIPLIERS = 0.4, 3.6
DOTS_PER_BEAT = 0.5, 8.0
SLIDER_VELOCITIES = 0.1, 10.0
FURTHEST_PX = 131_072.0  # An object with a longer slider is left out.
TICK_FROM_END_MS = 10.0  # A dot this close to an end of the slide is left out.
FORMAT = "osu file format v"
OLD_DOTS = 7  # Up to this format their distance ignores the slider speed.
# Downloaded archives are untrusted: refuse to unpack an absurdly large file.
LARGEST_CHART_BYTES = 8 * 1024 * 1024


@dataclass
class HitObject:
    kind: int
    x: float
    y: float
    start_ms: float
    end_ms: float
    new_combo: bool = False
    path: np.ndarray | None = field(default=None, repr=False)
    slides: int = 1
    dots_ms: tuple[float, ...] = ()  # When the ball passes one.

    @property
    def turns_ms(self) -> list[float]:
        """When the ball turns back at an end."""
        span = (self.end_ms - self.start_ms) / self.slides
        return [self.start_ms + n * span for n in range(1, self.slides)]

    @property
    def checks_ms(self) -> list[float]:
        """When the game looks whether the slider is held: dots and turns."""
        return sorted([*self.dots_ms, *self.turns_ms])

    def _slide_at(self, time_ms: float) -> tuple[int, float]:
        """The number of the slide, and the ball's share of the path."""
        progress = np.clip(
            (time_ms - self.start_ms) / (self.end_ms - self.start_ms), 0, 1
        )
        span = progress * self.slides
        index = min(int(span), self.slides - 1)
        local = span - index
        return index, 1 - local if index % 2 else local

    def position_at(self, time_ms: float) -> np.ndarray:
        """Slider ball position, or the fixed position of other objects."""
        if self.path is None or self.end_ms <= self.start_ms:
            return np.array([self.x, self.y], np.float32)
        _, share = self._slide_at(time_ms)
        return self.path[int(round(share * (len(self.path) - 1)))]

    def arrows_at(self, time_ms: float) -> list[int]:
        """The ends that show a reverse arrow, 0 for the head and -1.

        As in osu!lazer: the one for the first turn comes with the slider,
        and each other one when the ball leaves for the end before.
        """
        span = (self.end_ms - self.start_ms) / self.slides
        ends = set()
        for turn in range(1, self.slides):
            left = self.start_ms + turn * span - time_ms
            if left >= 0 and (turn == 1 or left <= 2 * span):
                ends.add(-1 if turn % 2 else 0)
        return sorted(ends)

    def way_from(self, time_ms: float, distances) -> tuple[np.ndarray, bool]:
        """Where the ball gets after these distances, but not past a turn.

        Also whether there is a turn at the end of this slide.
        """
        if self.path is None or self.end_ms <= self.start_ms:
            return np.tile([self.x, self.y], (len(distances), 1)), False
        index, share = self._slide_at(time_ms)
        path = self.path[::-1] if index % 2 else self.path
        steps = np.hypot(*np.diff(path, axis=0).T)
        passed = np.append(0.0, np.cumsum(steps))
        share = 1 - share if index % 2 else share
        reached = share * passed[-1] + np.asarray(distances)
        points = [np.interp(reached, passed, axis) for axis in path.T]
        return np.column_stack(points), index < self.slides - 1


def approach_rate_for(preempt_ms: float) -> float:
    """The inverse of `Chart.preempt_ms`; mods can leave 0 to 10."""
    if preempt_ms > 1200:
        return (1800 - preempt_ms) / 120
    return 5 + (1200 - preempt_ms) / 150


@dataclass
class Chart:
    name: str
    circle_size: float
    approach_rate: float
    overall_difficulty: float
    objects: list[HitObject]
    stack_leniency: float = 0.7
    beat_ms: float = 500.0  # At the start of the song.
    clock_rate: float = 1.0  # DT and HT also squeeze the hit windows.
    drain_rate: float = 5.0  # HP.

    @property
    def radius(self) -> float:
        return 54.4 - 4.48 * self.circle_size

    @property
    def preempt_ms(self) -> float:
        rate = self.approach_rate
        if rate < 5:
            return 1200 + 600 * (5 - rate) / 5
        return 1200 - 750 * (rate - 5) / 5

    @property
    def fade_in_ms(self) -> float:
        return 400 * min(1.0, self.preempt_ms / 450)

    @property
    def great_window_ms(self) -> float:
        return 80 - 6 * self.overall_difficulty


def _bezier(points: np.ndarray, samples: int) -> np.ndarray:
    t = np.linspace(0, 1, samples)[:, None]
    layer = [np.repeat(p[None], samples, 0) for p in points]
    while len(layer) > 1:
        layer = [a * (1 - t) + b * t for a, b in pairwise(layer)]
    return layer[0]


def _arc(points: np.ndarray, samples: int) -> np.ndarray | None:
    a, b, c = points.astype(np.float64)
    d = 2 * (
        a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1])
    )
    if abs(d) < 1e-3:
        return None
    squares = [(p**2).sum() for p in (a, b, c)]
    centre = np.array(
        [
            squares[0] * (b[1] - c[1])
            + squares[1] * (c[1] - a[1])
            + squares[2] * (a[1] - b[1]),
            squares[0] * (c[0] - b[0])
            + squares[1] * (a[0] - c[0])
            + squares[2] * (b[0] - a[0]),
        ]
    )
    centre /= d
    angles = [np.arctan2(*(p - centre)[::-1]) for p in (a, b, c)]
    sweep = (angles[2] - angles[0]) % (2 * np.pi)
    if (angles[1] - angles[0]) % (2 * np.pi) > sweep:
        sweep -= 2 * np.pi
    theta = angles[0] + np.linspace(0, 1, samples) * sweep
    radius = np.linalg.norm(a - centre)
    return centre + radius * np.stack([np.cos(theta), np.sin(theta)], 1)


def dots_passed(
    start_ms: float, end_ms: float, slides: int, every_ms: float
) -> tuple[float, ...]:
    """As in osu!lazer: counted from the head, on the way back as well."""
    span = (end_ms - start_ms) / slides
    if not 0 < every_ms < span:
        return ()
    offsets = np.arange(every_ms, span - TICK_FROM_END_MS, every_ms)
    passed = [
        start_ms + slide * span + (span - offsets if slide % 2 else offsets)
        for slide in range(slides)
    ]
    return tuple(np.sort(np.concatenate(passed)).tolist())


def slider_path(curve: str, start: np.ndarray, length: float) -> np.ndarray:
    """Return points evenly spaced by arc length along the slider body."""
    kind, *raw = curve.split("|")
    points = np.array(
        [start] + [[float(v) for v in p.split(":")] for p in raw]
    )
    path = _arc(points, 64) if kind == "P" and len(points) == 3 else None
    if path is None and kind == "L":
        path = points
    if path is None:
        # A repeated anchor separates independent Bezier segments.
        breaks = [
            i
            for i in range(1, len(points))
            if (points[i] == points[i - 1]).all()
        ]
        edges = [0, *breaks, len(points)]
        segments = [points[a:b] for a, b in pairwise(edges) if b - a > 1]
        path = np.concatenate([_bezier(s, 48) for s in segments] or [points])
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    keep = np.r_[True, steps > 1e-6]
    path = path[keep]
    if len(path) < 2:
        return np.repeat(np.asarray(start, np.float32)[None], 2, 0)
    distance = np.r_[
        0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))
    ]
    if length > distance[-1]:
        direction = (path[-1] - path[-2]) / np.linalg.norm(path[-1] - path[-2])
        path = np.vstack(
            [path, path[-1] + direction * (length - distance[-1])]
        )
        distance = np.r_[distance, length]
    wanted = np.linspace(0, length, max(2, int(length / 4)))
    return np.stack(
        [np.interp(wanted, distance, path[:, axis]) for axis in (0, 1)], 1
    ).astype(np.float32)


@dataclass
class _Sections:
    properties: dict[str, str] = field(default_factory=dict)
    timing: list[tuple[float, float, bool]] = field(default_factory=list)
    objects: list[list[str]] = field(default_factory=list)
    format: int = 14

    @property
    def first_beat_ms(self) -> float:
        beat_ms = next((t[1] for t in self.timing if t[2]), 500.0)
        return float(np.clip(beat_ms, *BEAT_MS))


def _read_sections(text: str) -> _Sections:
    section, found = "", _Sections()
    for line in map(str.strip, text.splitlines()):
        if not line or line.startswith("//"):
            continue
        if line.lstrip("\ufeff").startswith(FORMAT) and not section:
            found.format = int(line.rsplit("v", 1)[1])
            continue
        if line.startswith("["):
            section = line
        elif section == "[TimingPoints]":
            parts = line.split(",")
            uninherited = len(parts) < 7 or parts[6] != "0"
            found.timing.append(
                (float(parts[0]), float(parts[1]), uninherited)
            )
        elif section == "[HitObjects]":
            found.objects.append(line.split(","))
        elif ":" in line:
            key, value = line.split(":", 1)
            found.properties[key.strip()] = value.strip()
    return found


class _SliderClock:
    """Slider speed at a time; call it with times in ascending order."""

    def __init__(self, found: _Sections):
        base = float(found.properties.get("SliderMultiplier", 1.4))
        dots = float(found.properties.get("SliderTickRate", 1))
        self._base = float(np.clip(base, *SLIDER_MULTIPLIERS))
        self._dots_per_beat = float(np.clip(dots, *DOTS_PER_BEAT))
        self._old = found.format <= OLD_DOTS
        # Of two points at one time, the one without a beat of its own counts.
        self._timing = sorted(found.timing, key=lambda t: (t[0], not t[2]))
        self._cursor = 0
        self._beat_ms = found.first_beat_ms
        self._velocity, self._has_dots = 1.0, True

    def duration_ms(self, start_ms: float, length: float) -> float:
        """Return how long the ball needs for `length` osu! pixels."""
        timing = self._timing
        while (
            self._cursor < len(timing) and timing[self._cursor][0] <= start_ms
        ):
            _, value, uninherited = timing[self._cursor]
            if uninherited:
                self._beat_ms = float(np.clip(value, *BEAT_MS))
            faster = -100 / value if value < 0 else 1.0
            self._velocity = float(np.clip(faster, *SLIDER_VELOCITIES))
            self._has_dots = not np.isnan(value)
            self._cursor += 1
        speed = self._base * 100 * self._velocity
        return length / speed * self._beat_ms

    @property
    def dots_every_ms(self) -> float:
        """At the time of the last slider that was asked for."""
        if not self._has_dots:
            return 0.0
        velocity = self._velocity if self._old else 1.0
        return self._beat_ms / self._dots_per_beat / velocity


def _hit_object(parts: list[str], clock: _SliderClock) -> HitObject | None:
    x, y, start = (float(v) for v in parts[:3])
    flags = int(parts[3])
    new_combo = bool(flags & 4)
    if flags & 2:
        slides, length = int(parts[6]), float(parts[7])
        if length > FURTHEST_PX:
            return None
        end = start + clock.duration_ms(start, length) * slides
        path = slider_path(parts[5], np.array([x, y]), length)
        dots = dots_passed(start, end, slides, clock.dots_every_ms)
        return HitObject(
            SLIDER, x, y, start, end, new_combo, path, slides, dots
        )
    if flags & 8:
        end = max(start, float(parts[5]))  # The game allows the reverse.
        return HitObject(SPINNER, 256, 192, start, end, True)
    if flags & 1:
        return HitObject(CIRCLE, x, y, start, start, new_combo)
    return None


def parse_chart(text: str, name: str = "") -> Chart | None:
    """Parse one .osu file, or return None for other game modes."""
    found = _read_sections(text)
    properties = found.properties
    if properties.get("Mode", "0") != "0" or not found.objects:
        return None
    clock = _SliderClock(found)
    objects = [_hit_object(parts, clock) for parts in found.objects]
    difficulty = float(properties.get("OverallDifficulty", 5))
    return Chart(
        name or properties.get("Version", ""),
        float(properties.get("CircleSize", 5)),
        float(properties.get("ApproachRate", difficulty)),
        difficulty,
        [o for o in objects if o is not None],
        float(properties.get("StackLeniency", 0.7)),
        found.first_beat_ms,
        drain_rate=float(properties.get("HPDrainRate", 5)),
    )


def load_archive(path: str | Path) -> list[Chart]:
    """Read every osu!standard chart of one downloaded .osz file."""
    charts = []
    with zipfile.ZipFile(path) as archive:
        for entry in sorted(archive.infolist(), key=lambda e: e.filename):
            if not entry.filename.endswith(".osu"):
                continue
            if entry.file_size > LARGEST_CHART_BYTES:
                raise ValueError(f"Chart is too large: {entry.filename}")
            text = archive.read(entry).decode("utf-8-sig", errors="replace")
            chart = parse_chart(text, entry.filename)
            if chart is not None:
                charts.append(chart)
    return charts
