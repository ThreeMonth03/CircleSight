"""Endless practice charts: jumps, streams, tech and the rest, on demand.

Real charts to train on are few and downloading more needs the owner's OK, so
these are generated. A chart is a sequence of phrases on one beat; a family
decides which phrases are likely. The same seed always gives the same chart.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import zip_longest

import numpy as np

from osu_vision.datasets.beatmap import (
    CIRCLE,
    SLIDER,
    SPINNER,
    Chart,
    HitObject,
    dots_passed,
    slider_path,
)

FIELD = np.array([512.0, 384.0])
MARGIN = 24.0
SPINNER_MS = 300.0, 6000.0  # From the shortest to a long one.
# How often a circle before or after it lies in the middle, where the cursor
# then covers all there is to see of a spinner with Hidden; how far off in
# osu! pixels; and how often, and for how long, nothing comes before it.
IN_THE_MIDDLE, OFF_THE_MIDDLE = 0.35, 15.0
PAUSE_SHARE, PAUSE_MS = 0.3, (300.0, 3000.0)
# From one note of a double tap to the other, in time and in note radii. Most
# maps put both on one spot, but one in ten of theirs are over 2 radii apart.
DOUBLED_MS, DOUBLED_APART = (1.0, 35.0), 3.0
DOTTED_MS = 50.0, 300.0  # Between two dots of one slider.
DOUBLED_CHANCE, ON_ONE_SPOT = (0.05, 0.5), 0.4

# In beats, and mostly quarters: fifths and thirds are rare but do occur.
PILE_GAPS = 0.25, 0.5, 1 / 3, 1 / 6, 0.2, 0.125

# Sliders that begin while others run: how many at once, and in beats how long
# after one another they begin and how long they last. Many end together.
AT_ONCE, BEGIN_APART, LAST_BEATS = (2, 9), (0.25, 0.5, 1.0), (1.0, 8.0)
CROWD, CROWD_SHARE = (9, 21), 0.25  # Sometimes there are far more.
END_TOGETHER = 0.4
# From one head to the next: no farther than a fast hand gets in that time.
CROWDED_PX, REACHED_PX_MS = (30.0, 280.0), 1.6
STAYS = 0.2  # The share of heads that come up where the last one was.
# A chain: how long its sliders last, in beats, how long the hand rests after
# each, and how far from its end the next note lies.
LINK_BEATS, LINK_GAPS = (0.25, 0.5, 1.0, 2.0, 4.0), (0.0, 0.125, 0.25, 0.5)
OFTEN_SHORT, SHORT_GAPS = 0.5, (0.25, 0.5, 0.75)
BESIDE_PX = 24.0
# A landing: how long its slider lasts, and how long after it the note is due.
LANDING_MS, LANDED_MS, LANDING_PX = (30.0, 270.0), (45.0, 255.0), (40.0, 220.0)
COIL_PX, COIL_TURNS = (12.0, 36.0), (0.8, 2.0)  # Sliders curled up to a blob.
# A blanket: how many sliders lie side by side and how close, and how many
# notes come below them.
LAYERS, SIDE_BY_SIDE_PX, BELOW = (2, 8), (12.0, 60.0), (4, 17)
# Dots of several sliders come on the same beat, and only one can be had.
WITHOUT_DOTS = 0.7

# From one pair to the next. Much longer than a pair, so that only the pair
# itself is hard.
PAIR_REST_MS = 250.0


@dataclass(frozen=True)
class Level:
    """How hard a chart is: tempo, distances and slider speed."""

    bpm: tuple[float, float]
    jump_px: tuple[float, float]
    stream_px: tuple[float, float]
    slider_px_beat: tuple[float, float]


EASY = Level((90, 150), (60, 180), (12, 30), (90, 200))
HARD = Level((160, 290), (140, 330), (10, 65), (140, 380))

# Two keys almost together, down to 10 ms apart. The spots may differ a little.
PAIRS = Level((250, 1500), (60, 250), (-25, 25), (90, 200))
OWN_LEVEL = {"pair": PAIRS}  # Families that need another one than the rest.


class Writer:
    """Append objects while walking over the playfield in time."""

    def __init__(self, rng: np.random.Generator, level: Level, start_ms=0.0):
        self.rng, self.level = rng, level
        self.beat_ms = 60_000 / rng.uniform(*level.bpm)
        self.now = start_ms
        self.spot = rng.uniform((100, 80), (412, 304))
        self.heading = rng.uniform(0, 2 * np.pi)
        self.objects: list[HitObject] = []
        self._new_combo = True

    def wait(self, beats: float) -> None:
        self.now += beats * self.beat_ms

    def new_combo(self) -> None:
        self._new_combo = True

    def _combo(self) -> bool:
        flag, self._new_combo = self._new_combo, False
        return flag

    def move(self, distance: float, turn: float) -> None:
        """Step to a new spot, turning back at the edge of the field."""
        self.heading += turn
        goal = self.spot
        for _ in range(12):
            step = np.array([np.cos(self.heading), np.sin(self.heading)])
            goal = self.spot + distance * step
            if (goal >= MARGIN).all() and (goal <= FIELD - MARGIN).all():
                break
            self.heading += self.rng.uniform(0.4, 1.2)
        self.spot = np.clip(goal, MARGIN, FIELD - MARGIN)

    def room(self, length: float) -> tuple[np.ndarray, float]:
        """A way on which a slider of this length stays on the field.

        Where there is none, the slider gets as short as it has to be.
        """
        while True:
            heading = self.rng.uniform(0, 2 * np.pi)
            step = np.array([np.cos(heading), np.sin(heading)])
            end = self.spot + length * step
            if (end >= 0).all() and (end <= FIELD).all():
                return step, length
            length *= 0.95

    def circle(self) -> None:
        x, y = map(float, self.spot)
        self.objects.append(
            HitObject(CIRCLE, x, y, self.now, self.now, self._combo())
        )

    def slider(self, beats: float, length: float, slides=1, bend=0.0) -> None:
        """Add a slider whose whole duration is `beats`, and stay on it."""
        step = np.array([np.cos(self.heading), np.sin(self.heading)])
        # Turn towards the centre when the body would leave the field.
        if ((self.spot + step * length - FIELD / 2) * step).sum() > 200:
            step = -step
        self.bent(step, beats, length, slides, bend)

    def bent(
        self,
        step: np.ndarray,
        beats: float,
        length: float,
        slides: int,
        bend: float,
        dot_ms: float | None = None,
    ) -> None:
        """Add a slider that goes this way, with a dot on every beat."""
        side = np.array([-step[1], step[0]])
        middle = self.spot + step * length / 2 + side * bend * length
        end = self.spot + step * length
        curve = "B" + "".join(
            f"|{p[0]:.1f}:{p[1]:.1f}" for p in np.clip([middle, end], 0, FIELD)
        )
        path = slider_path(curve, self.spot.round(1), length)
        self.along(path, beats * self.beat_ms, slides, dot_ms or self.beat_ms)

    def along(
        self, path: np.ndarray, lasts_ms: float, slides: int, dot_ms: float
    ) -> None:
        """Add a slider with this path, and stay where it ends."""
        x, y = map(float, path[0])
        end_ms = self.now + lasts_ms
        dots = dots_passed(self.now, end_ms, slides, dot_ms)
        combo = self._combo()
        self.objects.append(
            HitObject(
                SLIDER, x, y, self.now, end_ms, combo, path, slides, dots
            )
        )
        self.spot = path[-1 if slides % 2 else 0].astype(np.float64)
        self.now = end_ms

    def spinner(self, beats: float) -> None:
        end = self.now + beats * self.beat_ms
        self.objects.append(HitObject(SPINNER, 256, 192, self.now, end, True))
        self.now = end


def jumps(w: Writer) -> None:
    """Circles far apart on halves of the beat, in a few usual shapes."""
    turn = w.rng.choice([np.pi, 2 * np.pi / 3, np.pi / 2, 4 * np.pi / 5, 0.0])
    distance = w.rng.uniform(*w.level.jump_px)
    gap = w.rng.choice([0.5, 1.0, 1 / 3], p=[0.75, 0.15, 0.1])
    for _ in range(w.rng.integers(4, 13)):
        w.circle()
        wobble = w.rng.normal(0, 0.15) if turn else w.rng.uniform(0, 6.3)
        w.move(distance * w.rng.uniform(0.8, 1.2), turn + wobble)
        w.wait(gap)


def stream(w: Writer) -> None:
    """A long run of quarter notes along a slowly turning curve."""
    spacing = w.rng.uniform(*w.level.stream_px)
    turn = w.rng.normal(0, 0.12)
    for _ in range(w.rng.integers(12, 41)):
        w.circle()
        w.move(spacing, turn + w.rng.normal(0, 0.03))
        w.wait(0.25)
    w.wait(0.25)


def burst(w: Writer) -> None:
    """Three to seven quarter notes, then a jump."""
    spacing = w.rng.uniform(0, w.level.stream_px[1] / 2)
    for _ in range(w.rng.choice([3, 5, 7])):
        w.circle()
        w.move(spacing, 0.0)
        w.wait(0.25)
    w.move(w.rng.uniform(*w.level.jump_px), w.rng.uniform(1.5, 4.7))
    w.wait(0.25)


def stack(w: Writer) -> None:
    """Notes on exactly one place, the last at times a slider."""
    gap = w.rng.choice([0.25, 0.5, 1.0])
    for _ in range(w.rng.integers(2, 7)):
        w.circle()
        w.wait(gap)
    if w.rng.random() < 0.4:
        w.slider(w.rng.choice([0.5, 1.0]), w.rng.uniform(40, 180))
    w.move(w.rng.uniform(*w.level.jump_px), w.rng.uniform(0, 6.3))


def pile(w: Writer) -> None:
    """A stream that hardly moves, or not at all: a drum roll on one spot."""
    drift, turn = w.rng.choice([0.0, w.rng.uniform(0, 3)]), w.rng.normal()
    gap = w.rng.choice([0.25, 0.5], p=[0.7, 0.3])
    for _ in range(w.rng.integers(3, 17)):
        w.circle()
        w.move(drift, turn)
        w.wait(gap)
        turn = 0.0
    w.move(w.rng.uniform(*w.level.jump_px), w.rng.uniform(0, 6.3))


def uneven_pile(w: Writer) -> None:
    """Notes on one spot whose rhythm changes on the way: to another fraction
    of the beat, bit by bit, or to a new tempo that stays."""
    count = int(w.rng.integers(4, 15))
    turn = w.rng.integers(2, count)
    gap, other = w.rng.choice(PILE_GAPS, 2, replace=False)
    kind = w.rng.choice(["fraction", "bit by bit", "tempo"])
    growth = w.rng.uniform(0.88, 1.08) if kind == "bit by bit" else 1.0
    for index in range(count):
        if index == turn and kind == "fraction":
            gap = other
        if index == turn and kind == "tempo":
            w.beat_ms = 60_000 / w.rng.uniform(*w.level.bpm)
        w.circle()
        w.wait(max(0.12, gap * growth**index))
    w.move(w.rng.uniform(*w.level.jump_px), w.rng.uniform(0, 6.3))


def pair(w: Writer) -> None:
    """Two notes a quarter apart, on one spot or nearly, and then a rest.

    At a high tempo both keys go down almost together.
    """
    for _ in range(w.rng.integers(2, 7)):
        w.circle()
        w.wait(0.25)
        if any(w.level.stream_px):
            apart = max(0.0, w.rng.uniform(*w.level.stream_px))
            w.move(apart, w.rng.uniform(0, 6.3))
        w.circle()
        w.move(w.rng.uniform(*w.level.jump_px), w.rng.uniform(0, 6.3))
        w.wait(PAIR_REST_MS / w.beat_ms)


def heap(w: Writer) -> None:
    """Very short sliders and circles on top of each other, in all directions.

    What is left of the last ones hides the next, as at 133 s of Nhelv.
    """
    middle, gap = w.spot.copy(), w.rng.choice([0.25, 0.5], p=[0.8, 0.2])
    spread, sliders = w.rng.uniform(6, 30), w.rng.uniform(0.5, 1.0)
    for _ in range(w.rng.integers(6, 32)):
        beside = middle + w.rng.normal(0, spread, 2).clip(-50, 50)
        w.spot = beside.clip(MARGIN, FIELD - MARGIN)
        w.heading = w.rng.uniform(0, 6.3)
        if w.rng.random() < sliders:
            lasts = w.rng.uniform(0.3, 0.8) * gap
            w.slider(lasts, w.rng.uniform(10, 60))
            w.wait(gap - lasts)
        else:
            w.circle()
            w.wait(gap)
    w.spot = middle
    w.move(w.rng.uniform(*w.level.jump_px), w.rng.uniform(0, 6.3))


def slider_pile(w: Writer) -> None:
    """Very short sliders that begin on one spot, or creep along slowly.

    Each hides the next, so that soon only the rhythm tells when to press.
    """
    creeps = w.rng.uniform(1, 8) if w.rng.random() < 0.6 else 0.0
    creeping, way = w.heading, w.rng.uniform(0, 2 * np.pi)
    lasts, length = w.rng.uniform(0.3, 0.8) * 0.25, w.rng.uniform(10, 70)
    for _ in range(w.rng.integers(8, 49)):
        head, w.heading = w.spot, way
        w.slider(lasts, length)
        w.wait(0.25 - lasts)
        w.spot, w.heading = head, creeping
        w.move(creeps, w.rng.normal(0, 0.05))
        creeping = w.heading
    w.move(w.rng.uniform(*w.level.jump_px), w.rng.uniform(0, 6.3))


def whips(w: Writer) -> None:
    """Sliders from one spot whose balls race far away, mostly to come back.

    Nobody can follow these. Who tries is away when the next one begins, as
    at 131 s of Nhelv [KATASTROPHE]: the hand has to stay where they start.
    That spot creeps along at times, as at 43 s.
    """
    head, turn = w.spot.copy(), w.rng.uniform(0, 2 * np.pi)
    gap = float(w.rng.choice([0.25, 0.5], p=[0.8, 0.2]))
    lasts, laps = w.rng.uniform(0.4, 0.97) * gap, int(w.rng.integers(1, 8))
    # Towards the middle, where there is room for a large round.
    inwards = FIELD / 2 - head
    inwards = inwards / max(1.0, float(np.hypot(*inwards)))
    radius, comes_back = w.rng.uniform(50, 160), w.rng.random() < 0.7
    angles = 2 * np.pi * np.linspace(0, laps, 24 * laps + 1)
    if not comes_back:
        angles = angles[: len(angles) - int(w.rng.integers(6, 18))]
    out = np.array([-inwards[1], inwards[0]]) * w.rng.choice([-1, 1])
    rounds = np.outer(1 - np.cos(angles), inwards)
    rounds += np.outer(np.sin(angles), out)
    corners = np.clip(head + radius * rounds, 0, FIELD).round(1)
    curve = "L" + "".join(f"|{x}:{y}" for x, y in corners[1:])
    walked = float(np.hypot(*np.diff(corners, axis=0).T).sum())
    path = slider_path(curve, corners[0], walked)
    creeps = w.rng.uniform(1, 12) if w.rng.random() < 0.5 else 0.0
    step = creeps * np.array([np.cos(turn), np.sin(turn)])
    for index in range(w.rng.integers(4, 25)):
        begins = np.clip(head + index * step, MARGIN, FIELD - MARGIN)
        here = (path + begins - head).astype(path.dtype)
        w.along(here, lasts * w.beat_ms, 1, np.inf)
        w.wait(gap - lasts)
    w.spot, w.heading = head, turn
    w.move(w.rng.uniform(*w.level.jump_px), 0.0)


def kick_sliders(w: Writer) -> None:
    """Very short sliders, each a quarter note long."""
    distance = w.rng.uniform(*w.level.jump_px) * 0.7
    for _ in range(w.rng.integers(3, 9)):
        w.slider(0.25, w.rng.uniform(25, 70))
        w.move(distance, w.rng.uniform(1.8, 4.5))
        w.wait(0.25)


def buzz_slider(w: Writer) -> None:
    """One tiny slider going back and forth."""
    slides = int(w.rng.integers(2, 8))
    w.slider(slides * w.rng.choice([0.25, 0.125]), 32.0, slides)
    w.move(w.rng.uniform(*w.level.jump_px), w.rng.uniform(0, 6.3))
    w.wait(0.5)


def long_sliders(w: Writer) -> None:
    for _ in range(w.rng.integers(1, 5)):
        beats = w.rng.choice([0.5, 1.0, 1.5, 2.0])
        speed = w.rng.uniform(*w.level.slider_px_beat)
        slides = int(w.rng.choice([1, 1, 1, 2, 3]))
        length = float(np.clip(speed * beats / slides, 40, 420))
        w.slider(beats, length, slides, w.rng.uniform(-0.4, 0.4))
        w.move(w.rng.uniform(20, w.level.jump_px[1]), w.rng.uniform(-1.5, 1.5))
        w.wait(0.5)


def flights(w: Writer) -> None:
    """Sliders whose balls fly off the screen and stay away for seconds.

    Dozens last at once, and their bodies cover every note but its ring, as
    at 142 s of Nhelv [KATASTROPHE].
    """
    gap = float(w.rng.choice([0.25, 0.5], p=[0.8, 0.2]))
    lasts_ms = min(3000.0, w.rng.uniform(3, 32) * gap * w.beat_ms)
    way, wide = w.rng.uniform(0, 2 * np.pi), w.rng.choice([0.0, 0.1])
    to_and_fro = np.pi * (w.rng.random() < 0.4)
    distance, apart = np.exp(w.rng.uniform(7, 11)), w.rng.uniform(5, 65)
    for _ in range(w.rng.integers(6, 33)):
        head, heading, begins = w.spot, w.heading, w.now
        way += wide * w.rng.normal()
        ahead = head + 100 * np.array([np.cos(way), np.sin(way)])
        curve = f"L|{ahead[0]:.1f}:{ahead[1]:.1f}"
        path = slider_path(curve, head, distance)
        w.along(path, lasts_ms, 1, np.inf)
        w.spot, w.heading, w.now = head, heading, begins
        w.move(apart, to_and_fro + w.rng.normal(0, 0.5))
        w.wait(gap)
    w.now += lasts_ms


def extreme_sliders(w: Writer) -> None:
    """Sliders that last for seconds, or cross the field in a moment.

    Real charts have few of either, so they would hardly be practised.
    """
    if w.rng.random() < 0.5:
        slides = int(w.rng.choice([1, 1, 2, 4]))
        length = w.rng.uniform(150, 420)
        lasts_ms = w.rng.uniform(1200, 4000)
    else:
        slides = int(w.rng.choice([1, 1, 1, 2]))
        length = w.rng.uniform(220, 400)
        lasts_ms = slides * length / w.rng.uniform(1.2, 3.0)
    w.slider(lasts_ms / w.beat_ms, length, slides, w.rng.uniform(-0.5, 0.5))
    w.move(w.rng.uniform(*w.level.jump_px), w.rng.uniform(0, 6.3))
    w.wait(w.rng.choice([0.5, 1.0]))


def overlapping_sliders(w: Writer) -> None:
    """Sliders that begin while others still run, and circles among them.

    One key serves all, so the cursor goes from the end of one to the next.
    Hardly any chart has them, but those that do have up to dozens at once.
    """
    first_ms, apart = w.now, float(w.rng.choice(BEGIN_APART))
    crowd = w.rng.random() < CROWD_SHARE
    count = int(w.rng.integers(*(CROWD if crowd else AT_ONCE)))
    together = w.rng.random() < END_TOGETHER
    longest = max(w.rng.uniform(*LAST_BEATS), apart * count)
    dot_ms = np.inf if w.rng.random() < WITHOUT_DOTS else w.beat_ms
    farthest = min(CROWDED_PX[1], REACHED_PX_MS * apart * w.beat_ms)
    last_ms = first_ms
    for number in range(count):
        head = w.spot
        w.now = first_ms + number * apart * w.beat_ms
        if number and w.rng.random() < 0.15:
            w.circle()
        else:
            beats = longest - number * apart
            if not together:
                beats = w.rng.uniform(min(apart, LAST_BEATS[0]), longest)
            slides = int(w.rng.choice([1, 1, 1, 2]))
            speed = w.rng.uniform(*w.level.slider_px_beat)
            length = float(np.clip(speed * beats / slides, 20, 420))
            step, length = w.room(length)
            bend = w.rng.uniform(-0.2, 0.2)
            w.bent(step, beats, length, slides, bend, dot_ms)
        last_ms, w.spot = max(last_ms, w.now), head
        distance = w.rng.uniform(CROWDED_PX[0], max(CROWDED_PX[0], farthest))
        if w.rng.random() >= STAYS:
            w.move(distance, w.rng.uniform(0, 2 * np.pi))
    w.now = last_ms
    w.wait(w.rng.choice([0.5, 1.0]))


def chained_sliders(w: Writer) -> None:
    """Every note lies where the slider before it ends, or beside that.

    So it comes up below the ball, inside the circle around it. With HD the
    body of a short slider darkens so fast that its end looks like a note
    about to be due, just when the next one comes up below it.
    """
    for _ in range(w.rng.integers(3, 9)):
        beats, gaps = float(w.rng.choice(LINK_BEATS)), LINK_GAPS
        if w.rng.random() < OFTEN_SHORT:
            beats, gaps = LINK_BEATS[0], SHORT_GAPS
        slides = int(w.rng.choice([1, 1, 1, 2]))
        speed = w.rng.uniform(*w.level.slider_px_beat)
        step, length = w.room(float(np.clip(speed * beats / slides, 30, 420)))
        w.bent(step, beats, length, slides, w.rng.uniform(-0.3, 0.3))
        w.move(w.rng.uniform(0, BESIDE_PX), w.rng.uniform(0, 6.3))
        w.wait(float(w.rng.choice(gaps)))
        if w.rng.random() < 0.3:
            w.circle()
            w.wait(0.25)
    w.move(w.rng.uniform(*w.level.jump_px), w.rng.uniform(0, 6.3))
    w.wait(0.5)


def landing(w: Writer) -> None:
    """A slider and a note on its end, with nothing else about."""
    lasts, landed = (
        w.rng.uniform(*span) / w.beat_ms for span in (LANDING_MS, LANDED_MS)
    )
    step, length = w.room(w.rng.uniform(*LANDING_PX))
    w.bent(step, lasts, length, 1, w.rng.choice([0.0, 0.0, 0.2, -0.2]))
    w.wait(landed)
    if w.rng.random() < 0.5:
        w.circle()
    else:
        step, length = w.room(w.rng.uniform(*LANDING_PX))
        w.bent(step, lasts, length, 1, 0.0)
    w.move(w.rng.uniform(*w.level.jump_px), w.rng.uniform(0, 6.3))
    w.wait(w.rng.uniform(1, 3))


def coils(w: Writer) -> None:
    """Short sliders curled up to a blob, and notes that lie inside of it."""
    for _ in range(w.rng.integers(2, 7)):
        radius = w.rng.uniform(*COIL_PX)
        middle = np.clip(w.spot, radius, FIELD - radius)
        turns = w.rng.uniform(*COIL_TURNS) * w.rng.choice([-1, 1])
        angles = 2 * np.pi * np.linspace(0, turns, 32) + w.rng.uniform(0, 6.3)
        ring = np.column_stack([np.cos(angles), np.sin(angles)])
        corners = (middle + radius * ring).round(1)
        curve = "L" + "".join(f"|{x}:{y}" for x, y in corners[1:])
        walked = np.hypot(*np.diff(corners, axis=0).T).sum()
        path = slider_path(curve, corners[0], float(walked))
        beats = float(w.rng.choice([0.25, 0.25, 0.5, 1.0]))
        w.along(path, beats * w.beat_ms, 1, np.inf)
        w.wait(float(w.rng.choice(SHORT_GAPS)))
        w.spot = middle + w.rng.uniform(-0.6, 0.6, 2) * radius
        creeps, turn = w.rng.choice([0.0, 0.0, w.rng.uniform(3, 30)]), 6.3
        gap = w.rng.choice([0.125, 0.25], p=[0.3, 0.7])
        for _ in range(w.rng.integers(1, 5)):
            w.circle()
            w.move(creeps, w.rng.uniform(0, turn))
            turn = 0.0
            w.wait(gap)
        if w.rng.random() < 0.3:
            w.slider(gap, w.rng.uniform(20, 120))
            w.wait(gap)
        w.move(w.rng.uniform(*w.level.jump_px), w.rng.uniform(0, 6.3))
        w.wait(0.25)


def blanket(w: Writer) -> None:
    """Long sliders side by side, and notes that lie below them.

    What comes later is drawn below, so that only the approach circles of
    these notes can be seen.
    """
    first_ms, apart = w.now, float(w.rng.choice(BEGIN_APART[:2]))
    step, length = w.room(float(w.rng.uniform(180, 420)))
    side = np.array([-step[1], step[0]]) * w.rng.uniform(*SIDE_BY_SIDE_PX)
    if ((w.spot - FIELD / 2) * side).sum() > 0:
        side = -side  # Towards the middle, where there is room.
    layers, below = w.rng.integers(*LAYERS), w.rng.integers(*BELOW)
    lasts = float((layers + below) * apart + w.rng.uniform(0, 2))
    corner = w.spot
    for number in range(layers):
        w.now = first_ms + number * apart * w.beat_ms
        w.spot = np.clip(corner + number * side, 0, FIELD)
        w.bent(step, lasts - number * apart, length, 1, 0.0, np.inf)
    end_ms = w.now
    w.spot = corner + step * length * w.rng.uniform(0, 1)
    farthest = REACHED_PX_MS * apart * w.beat_ms
    for number in range(layers, layers + below):
        # Anywhere below, but not too far from the last one.
        goal = corner + step * length * w.rng.uniform(0, 1)
        goal = goal + side * w.rng.uniform(0, layers - 1)
        away = goal - w.spot
        share = min(1.0, farthest / max(1.0, float(np.hypot(*away))))
        w.spot = head = np.clip(w.spot + away * share, 0, FIELD)
        w.now = first_ms + number * apart * w.beat_ms
        if w.rng.random() < 0.5:
            w.circle()
        else:
            way, run = w.room(float(w.rng.uniform(30, 300)))
            w.bent(way, w.rng.uniform(0.25, 3), run, 1, 0.0, np.inf)
        end_ms, w.spot = max(end_ms, w.now), head
    w.now = end_ms
    w.wait(w.rng.choice([0.5, 1.0]))


def _wandering(w: Writer, length: float, apart: float) -> np.ndarray:
    """Corners of a way that turns at right angles and may cross itself."""
    low, high = np.full(2, MARGIN), FIELD - MARGIN
    corners, left = [np.clip(w.spot, low, high)], length
    axis = int(w.rng.integers(2))
    while left > 1:
        spot = corners[-1].copy()
        run = min(left, apart * w.rng.uniform(1, 5))
        run *= w.rng.choice([-1.0, 1.0])
        if not low[axis] <= spot[axis] + run <= high[axis]:
            run = -run
        spot[axis] = np.clip(spot[axis] + run, low[axis], high[axis])
        left -= max(1.0, abs(spot[axis] - corners[-1][axis]))
        corners.append(spot)
        axis = 1 - axis
    return np.array(corners)


def _winding(w: Writer, length: float, apart: float) -> np.ndarray:
    """Corners of a way back and forth, in corridors `apart` from each other.

    At the side of the field it comes back between those that are there.
    """
    low, high = np.full(2, MARGIN), FIELD - MARGIN
    along = int(w.rng.integers(2))
    across = 1 - along
    reach = w.rng.uniform(0.3, 1.0) * (high - low)[along]
    start = np.clip(w.spot, low, high)
    start[along] = w.rng.uniform(low[along], high[along] - reach)
    ends = start[along], start[along] + reach
    corners, left = [start], length
    step = apart * w.rng.choice([-1.0, 1.0])
    while left > 1:
        spot = corners[-1].copy()
        if len(corners) % 2:
            spot[along] = ends[len(corners) // 2 % 2 == 0]
        elif low[across] <= spot[across] + step <= high[across]:
            spot[across] += step
        else:
            step = -step
            spot[across] += step / 2
        run = np.abs(spot - corners[-1]).sum()
        share = min(1.0, left / run)
        corners.append(corners[-1] + share * (spot - corners[-1]))
        left -= run
    return np.array(corners)


def maze_slider(w: Writer) -> None:
    """One very long slider whose corridors lie so close that its body is a
    single blob: only the dots and the ball tell the way."""
    lasts_ms = w.rng.uniform(1200, 4500)
    length = lasts_ms * w.rng.uniform(0.3, 1.7)
    way = _winding if w.rng.random() < 0.6 else _wandering
    corners = way(w, length, w.rng.uniform(18, 90)).round(1)
    curve = "L" + "".join(f"|{x}:{y}" for x, y in corners[1:])
    walked = np.abs(np.diff(corners, axis=0)).sum()
    path = slider_path(curve, corners[0], float(walked))
    w.along(path, lasts_ms, 1, w.beat_ms / w.rng.choice([1, 2]))
    w.move(w.rng.uniform(*w.level.jump_px), w.rng.uniform(0, 6.3))
    w.wait(w.rng.choice([0.5, 1.0]))


def tech(w: Writer) -> None:
    """Changing rhythm, spacing and slider speed on almost every note."""
    for _ in range(w.rng.integers(5, 14)):
        gap = w.rng.choice([0.25, 1 / 3, 1 / 6, 0.5, 0.75, 0.125, 1.0])
        if gap >= 0.25 and w.rng.random() < 0.45:
            speed = w.rng.uniform(80, 1.6 * w.level.slider_px_beat[1])
            length = float(np.clip(speed * gap, 25, 380))
            w.slider(gap, length, bend=w.rng.uniform(-0.6, 0.6))
            gap = w.rng.choice([0.25, 0.5])
        else:
            w.circle()
        # Short gaps stay close, so that a hand could still play them.
        reach = w.level.jump_px[1] * min(1.0, gap * w.beat_ms / 150)
        w.move(w.rng.uniform(0, reach), w.rng.uniform(0, 6.3))
        w.wait(gap)


def rest(w: Writer) -> None:
    if w.rng.random() < 0.15:
        w.spinner(float(w.rng.choice([4, 8])))
        w.wait(1)
    w.wait(float(w.rng.choice([1, 2, 4])))


Phrase = Callable[[Writer], None]
FAMILIES: dict[str, dict[Phrase, float]] = {
    "jump": {jumps: 0.85, stack: 0.05, long_sliders: 0.1},
    "stream": {stream: 0.75, burst: 0.2, jumps: 0.05},
    "tech": {tech: 0.6, kick_sliders: 0.15, buzz_slider: 0.15, burst: 0.1},
    "stack": {stack: 0.7, burst: 0.2, jumps: 0.1},
    "pile": {pile: 0.8, jumps: 0.2},
    "uneven pile": {uneven_pile: 0.75, pile: 0.1, jumps: 0.15},
    "pair": {pair: 1.0},
    "heap": {heap: 0.8, jumps: 0.2},
    "slider pile": {slider_pile: 0.45, whips: 0.35, jumps: 0.2},
    "slider": {long_sliders: 0.65, kick_sliders: 0.2, buzz_slider: 0.15},
    "extreme slider": {extreme_sliders: 0.85, jumps: 0.15},
    "chain": {chained_sliders: 0.5, coils: 0.4, jumps: 0.1},
    "coil": {coils: 1.0},
    "landing": {landing: 1.0},
    "maze": {maze_slider: 0.6, jumps: 0.4},
    "overlap": {overlapping_sliders: 0.5, blanket: 0.35, jumps: 0.15},
    "flight": {flights: 0.8, jumps: 0.2},
    "mixed": {
        jumps: 0.22,
        stream: 0.12,
        burst: 0.14,
        stack: 0.12,
        kick_sliders: 0.1,
        buzz_slider: 0.06,
        long_sliders: 0.12,
        tech: 0.12,
    },
}


@dataclass(frozen=True)
class Difficulty:
    approach_rate: float = 9.0
    circle_size: float = 4.0
    overall_difficulty: float = 8.0


def practice_chart(
    family: str,
    rng: np.random.Generator,
    seconds: float,
    level: Level = HARD,
    difficulty: Difficulty | None = None,
) -> Chart:
    """Generate `seconds` of one family, starting at chart time zero."""
    difficulty = difficulty or Difficulty()
    phrases, chances = zip(*FAMILIES[family].items(), strict=True)
    writer = Writer(rng, level)
    while writer.now < seconds * 1000:
        writer.new_combo()
        phrases[rng.choice(len(phrases), p=chances)](writer)
        if rng.random() < 0.2:
            rest(writer)
    return Chart(
        family,
        difficulty.circle_size,
        difficulty.approach_rate,
        difficulty.overall_difficulty,
        writer.objects,
        beat_ms=writer.beat_ms,
        **({"stack_leniency": 0.0} if "pile" in family else {}),
    )


def with_spinner(chart: Chart, rng: np.random.Generator) -> Chart:
    """Put a spinner somewhere in a chart, instead of the notes there."""
    first, last = chart.objects[0].start_ms, chart.objects[-1].end_ms
    start = float(rng.uniform(first, last))
    end = start + float(np.exp(rng.uniform(*np.log(SPINNER_MS))))
    spinner = HitObject(SPINNER, 256, 192, start, end, True)
    # A note may come right after the end, or a beat later.
    until = end + rng.uniform(20, 500)
    pause = rng.uniform(*PAUSE_MS) if rng.random() < PAUSE_SHARE else 100.0
    before = [obj for obj in chart.objects if obj.end_ms < start - pause]
    after = [obj for obj in chart.objects if obj.start_ms > until]
    before[-1:] = [_perhaps_in_the_middle(obj, rng) for obj in before[-1:]]
    after[:1] = [_perhaps_in_the_middle(obj, rng) for obj in after[:1]]
    return replace(chart, objects=[*before, spinner, *after])


def _perhaps_in_the_middle(
    note: HitObject, rng: np.random.Generator
) -> HitObject:
    if note.kind != CIRCLE or rng.random() > IN_THE_MIDDLE:
        return note
    x, y = rng.normal((256, 192), OFF_THE_MIDDLE)
    return replace(note, x=float(x), y=float(y))


def with_doubles(chart: Chart, rng: np.random.Generator) -> Chart:
    """Let another circle follow some of them, too soon for the same finger.

    The notes around stay, so double taps come up in the middle of anything.
    """
    gap_ms, chance = rng.uniform(*DOUBLED_MS), rng.uniform(*DOUBLED_CHANCE)
    farthest = 0.0 if rng.random() < ON_ONE_SPOT else DOUBLED_APART
    objects = []
    for obj, after in zip_longest(chart.objects, chart.objects[1:]):
        objects.append(obj)
        room_ms = after.start_ms - obj.start_ms if after else np.inf
        if obj.kind != CIRCLE or room_ms < 2 * gap_ms or rng.random() > chance:
            continue
        apart, way = (
            rng.uniform(0, farthest) * chart.radius,
            rng.uniform(0, 6.3),
        )
        x = float(np.clip(obj.x + apart * np.cos(way), 0, FIELD[0]))
        y = float(np.clip(obj.y + apart * np.sin(way), 0, FIELD[1]))
        when = obj.start_ms + gap_ms
        objects.append(HitObject(CIRCLE, x, y, when, when))
    return replace(chart, objects=objects)


def with_dots(chart: Chart, rng: np.random.Generator) -> Chart:
    """Put dots on every slider that lasts long enough for one.

    Few sliders of real charts have any, but long and winding ones do.
    """
    every_ms = float(rng.uniform(*DOTTED_MS))
    objects = [
        replace(
            obj,
            dots_ms=dots_passed(
                obj.start_ms, obj.end_ms, obj.slides, every_ms
            ),
        )
        if obj.kind == SLIDER
        else obj
        for obj in chart.objects
    ]
    return replace(chart, objects=objects)
