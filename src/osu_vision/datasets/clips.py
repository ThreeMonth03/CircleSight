"""Training examples: a few consecutive frames and the labels of the newest.

Every example is drawn fresh from a seed. Most come from generated practice
charts, some from the real charts that training may read.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from itertools import islice, pairwise

import numpy as np

from osu_vision.datasets import drawing
from osu_vision.datasets.beatmap import (
    CIRCLE,
    SLIDER,
    SPINNER,
    Chart,
    HitObject,
)
from osu_vision.datasets.interface import Interface, render_menu
from osu_vision.datasets.labels import BEYOND_EDGE, Labels
from osu_vision.datasets.mods import SPEEDS, at_speed
from osu_vision.datasets.patterns import (
    EASY,
    HARD,
    OWN_LEVEL,
    practice_chart,
    with_dots,
    with_spinner,
)
from osu_vision.datasets.scene import (
    Painter,
    Play,
    Timeline,
    label_moment,
)
from osu_vision.datasets.stacking import perhaps_unshifted, stacked
from osu_vision.datasets.style import (
    OSU_CENTRE,
    Skin,
    Style,
    fit_chart,
    sample_style,
)
from osu_vision.datasets.verdicts import GREAT, MEH, MISS, OK
from osu_vision.frame import HEIGHT, HISTORY_LAGS_MS, WIDTH

MENU_SHARE, REAL_CHART_SHARE = 0.06, 0.4
LIGHT_SHARE, LIGHT_RADIUS = 0.12, (74.0, 135.0)  # The FL mod.
POOR_SHARE = 0.4  # Pictures of a game that goes badly.
BREAK_SHARE = 0.06  # Moments with an empty field and only the cursor.
# Charts drawn so far aside that notes lie across the edge of the picture.
ASIDE_SHARE, ASIDE_PX = 0.1, 80.0
# Moments of which one note lies right across an edge. Few do by chance, and
# those with their middle off-screen were seen one time in six.
EDGE_SHARE = 0.05
# Other players have other cursors, and the game can scale them with the
# circles: then they are a quarter as large at CS 10 as at CS 4.
OTHER_CURSORS, CURSOR_SIZES = 0.5, (0.25, 1.7)
SPINNER_SHARE = 0.1  # Charts that get one, on top of those that have some.
DOTTED_SHARE = 0.6  # Charts whose sliders all get dots: most are too short.
# Crowded charts are the hard ones, so they are drawn more often.
FAMILY_SHARES = {
    "jump": 0.04,
    "stream": 0.08,
    "pair": 0.07,
    "tech": 0.07,
    "stack": 0.08,
    "pile": 0.05,
    "uneven pile": 0.03,
    "heap": 0.06,
    "slider pile": 0.04,
    "slider": 0.07,
    "chain": 0.10,
    "extreme slider": 0.06,
    "maze": 0.08,
    "overlap": 0.08,
    "flight": 0.02,
    "mixed": 0.07,
}
# Where the cursor follows a ball it is on it, give or take some pixels.
HELD_SHARE, HELD_PX, HELD_LAG_MS = 0.7, 5.0, 10.0
# How often a cursor rests this close to the middle while there is a spinner.
# With HD that is a dot, which the cursor hides when it lies within its glow.
RESTS_SHARE, RESTS_PX, GLOW_PX = 0.6, 30.0, 6.0
# Where notes come up on sliders that still show. That passes so quickly that
# by chance only one note in seven thousand is seen like this.
# Most show little else, since among many notes it is learned very slowly.
COVERED_SHARES = {
    "landing": 0.3,
    "coil": 0.4,
    "chain": 0.1,
    "slider pile": 0.07,
    "heap": 0.06,
    "overlap": 0.07,
}
NEW, HARD_HIDDEN = (0.45, 0.95), 0.85  # Of its time on the screen, left.
# Notes whose discs lie below the bodies of many sliders. Only their rings
# tell of them, so most are drawn without HD.
BURIED_SHARES = {"flight": 0.5, "slider pile": 0.35, "overlap": 0.15}
BURIED, BURIED_HIDDEN = (0.1, 0.95), 0.3
# Notes on one spot. By chance one picture in two hundred shows some with HD
# that stay for less than 330 ms.
STACK_SHARES = {"stack": 0.6, "pile": 0.15, "uneven pile": 0.15, "heap": 0.1}
STACKED = 0.33, 0.95
ONE_SPOT = 0.55  # In note radii.
PLAIN_SHARE = 0.5  # With the skin of the lab on black, as in most plays.
# With HD they were misread only where notes stay for about 300 ms, as at AR10
# with DT. Notes that stay 450 ms were never misread.
BRIEF_SHARE, BRIEF_MS = 0.7, (270.0, 450.0)
MOMENTS_PER_CHART = 5
SECONDS_PER_CHART = 8.0


@dataclass(frozen=True)
class Clip:
    """Frames side by side in the channel axis, newest first."""

    pixels: np.ndarray
    labels: Labels


class WanderingCursor:
    """A cursor that may sit on any visible object, or anywhere else."""

    def __init__(self, rng: np.random.Generator, spots: np.ndarray):
        self.visible = rng.random() < 0.85
        self.point = rng.uniform((0, 0), (WIDTH, HEIGHT))
        if len(spots) and rng.random() < 0.5:
            self.point = spots[rng.integers(len(spots))] + rng.normal(0, 5, 2)
        # Pixels per ms. In breaks it rests, and must not look like a note.
        self.velocity = rng.normal(0, 0.35, 2) * (rng.random() < 0.75)
        self.trail_ms = rng.uniform(10, 45)
        self.size, self.glow = 1.0, drawing.CYAN
        if rng.random() < OTHER_CURSORS:
            self.size = float(np.exp(rng.uniform(*np.log(CURSOR_SIZES))))
            self.glow = tuple(rng.integers(20, 256, 3).tolist())

    def hold(self, ball: np.ndarray, velocity: np.ndarray) -> None:
        self.point, self.velocity = ball, velocity

    def at(self, lag_ms: float) -> np.ndarray:
        return self.point - self.velocity * lag_ms

    def hides(self, spot: np.ndarray, radius: float) -> bool:
        """Whether nothing is to be seen of a dot of this size."""
        apart = float(np.hypot(*(self.at(0.0) - spot)))
        return self.visible and apart + radius < GLOW_PX * self.size

    def draw(self, image, lag_ms: float) -> None:
        if self.visible:
            point = self.at(lag_ms)
            before = point - self.velocity * self.trail_ms
            drawing.cursor(image, point, before, self.size, self.glow)


def sample_lags(rng: np.random.Generator) -> list[float]:
    """Capture is uneven, and a fresh stream has no older frames yet."""
    if rng.random() < 0.04:
        return [0.0] * len(HISTORY_LAGS_MS)
    return [
        lag + rng.uniform(-8, 8) if lag else 0.0 for lag in HISTORY_LAGS_MS
    ]


def menu_clip(rng: np.random.Generator) -> Clip:
    image, cursor = render_menu(rng), WanderingCursor(rng, np.empty((0, 2)))
    frames = []
    for lag in sample_lags(rng):
        frame = image.copy()
        cursor.draw(frame, lag)
        frames.append(frame)
    return Clip(np.concatenate(frames, 2), Labels())


def _excerpt(chart: Chart, rng: np.random.Generator) -> Chart:
    """A few seconds of a longer chart, so that drawing stays quick."""
    first = int(rng.integers(max(1, len(chart.objects) - 8)))
    until = chart.objects[first].start_ms + SECONDS_PER_CHART * 1000
    chosen = [o for o in chart.objects[first:] if o.start_ms < until]
    return replace(chart, objects=chosen)


def sample_chart(
    charts: list[Chart], style: Style, rng: np.random.Generator
) -> Chart:
    if charts and rng.random() < REAL_CHART_SHARE:
        chart = _excerpt(charts[rng.integers(len(charts))], rng)
        if rng.random() < 0.4:
            chart = at_speed(chart, rng.choice(list(SPEEDS.values())))
    else:
        # Slow approach rates belong to easier charts, but not always.
        hard = rng.random() < (0.7 if style.preempt < 900 else 0.35)
        family = rng.choice(
            list(FAMILY_SHARES), p=list(FAMILY_SHARES.values())
        )
        level = OWN_LEVEL.get(str(family), HARD if hard else EASY)
        chart = practice_chart(family, rng, SECONDS_PER_CHART, level)
    if rng.random() < SPINNER_SHARE:
        chart = with_spinner(chart, rng)
    if rng.random() < DOTTED_SHARE:
        chart = with_dots(chart, rng)
    chart = perhaps_unshifted(chart, rng)
    return stacked(fit_chart(chart, style))


def sample_play(timeline: Timeline, rng: np.random.Generator) -> Play:
    """Hits land around the right time; some notes are left standing."""
    play = Play(timeline)
    count = len(play.gone_ms)
    play.gone_ms += rng.normal(0, 7, count)
    if rng.random() < POOR_SHARE:
        late = rng.random(count) < rng.uniform(0.1, 0.8)
        play.gone_ms[late] += rng.uniform(0, 130, int(late.sum()))
        marks = rng.choice((OK, MEH, MISS), count, p=(0.45, 0.2, 0.35))
        play.results = np.where(late, marks, GREAT)
        play.lost_ends = rng.random(count) < 0.3
    play.followed = set(np.flatnonzero(rng.random(count) < 0.7).tolist())
    play.first_visible = rng.random() < 0.8
    return play


def _comes_up_on_slider(chart: Chart) -> list[HitObject]:
    """Notes that appear where the slider before them ends or began."""
    found = []
    for before, note in pairwise(chart.objects):
        shows = before.end_ms > note.start_ms - chart.preempt_ms
        if before.kind != SLIDER or note.kind == SPINNER or not shows:
            continue
        ends = [before.position_at(before.end_ms), (before.x, before.y)]
        away = np.hypot(*(np.array(ends) - (note.x, note.y)).T)
        if away.min() < chart.radius:
            found.append(note)
    return found


def _stands_on_another(chart: Chart) -> list[HitObject]:
    """Notes on the spot of an earlier one that shows at the same time."""
    found = []
    for before, note in pairwise(chart.objects):
        away = np.hypot(before.x - note.x, before.y - note.y)
        shows = before.start_ms > note.start_ms - chart.preempt_ms
        if shows and away < ONE_SPOT * chart.radius:
            found.append(note)
    return [note for note in found if note.kind != SPINNER]


def _moment(timeline: Timeline, style: Style, rng) -> float:
    objects = timeline.chart.objects
    if rng.random() < BREAK_SHARE:
        return objects[-1].end_ms + rng.uniform(150, 900)
    spinners = [obj for obj in objects if obj.kind == SPINNER]
    if spinners and rng.random() < 0.5:
        anchor = spinners[rng.integers(len(spinners))]
        return rng.uniform(anchor.start_ms - 150, anchor.end_ms + 150)
    anchor = objects[rng.integers(len(objects))]
    if rng.random() < 0.25 and anchor.kind != CIRCLE:
        return rng.uniform(anchor.start_ms, anchor.end_ms)
    return anchor.start_ms - rng.uniform(-60, style.preempt * 0.9)


def _held_ball(
    timeline: Timeline, style: Style, play: Play, now: float
) -> tuple[np.ndarray, np.ndarray] | None:
    """The place and the pixels per ms of a ball that is being followed."""
    for shown in timeline.going_on(now):
        if shown.obj.kind == SLIDER and shown.index in play.followed:
            here, before = (
                style.to_pixels(shown.obj.position_at(at_ms))
                for at_ms in (now, now - HELD_LAG_MS)
            )
            return here, (here - before) / HELD_LAG_MS
    return None


def _rest_beside(
    cursor: WanderingCursor, spot: np.ndarray, rng: np.random.Generator
) -> None:
    angle, away = rng.uniform(0, 2 * np.pi), rng.uniform(0, RESTS_PX)
    way = np.array([np.cos(angle), np.sin(angle)])
    cursor.hold(spot + away * way, rng.normal(0, 0.05, 2))


def _hides_spinner(cursor: WanderingCursor, style: Style) -> bool:
    """With HD and no disc, nothing else of it is to be seen."""
    dot = style.skin.spinner_dot * style.scale
    bare = style.hidden and not style.skin.disc
    return bare and cursor.hides(style.to_pixels(OSU_CENTRE), dot)


def _across_an_edge(
    note: HitObject, style: Style, rng: np.random.Generator
) -> Style:
    """Move the field until the middle of a note is about at an edge."""
    far = np.array([WIDTH - 1.0, HEIGHT - 1.0])
    spot = rng.uniform((0, 0), far)
    axis = int(rng.integers(2))
    beyond = style.radius * rng.uniform(-BEYOND_EDGE, BEYOND_EDGE)
    spot[axis] = far[axis] + beyond if rng.random() < 0.5 else -beyond
    here = style.to_pixels((note.x, note.y))
    return replace(style, shift=style.shift + spot - here)


def chart_clip(
    timeline: Timeline, style: Style, rng, now: float | None = None
) -> Clip:
    """One picture with its past, at a moment that is drawn unless given."""
    if now is None:
        now = _moment(timeline, style, rng)
    play = sample_play(timeline, rng)
    spots = [
        style.to_pixels((shown.obj.x, shown.obj.y))
        for shown in timeline.near(now, style.preempt)
    ]
    interface, cursor = Interface(rng), WanderingCursor(rng, np.array(spots))
    held = _held_ball(timeline, style, play, now)
    if held and rng.random() < HELD_SHARE:
        ball, velocity = held
        cursor.hold(ball + rng.normal(0, HELD_PX, 2), velocity)
    spins = any(s.obj.kind == SPINNER for s in timeline.going_on(now))
    if spins and rng.random() < RESTS_SHARE:
        _rest_beside(cursor, style.to_pixels(OSU_CENTRE), rng)
    light = 0.0
    if rng.random() < LIGHT_SHARE:
        light = style.scale * rng.uniform(*LIGHT_RADIUS)
    behind_ms = rng.uniform(0, 80)  # The light follows with a delay.
    dimmed = play.follows(timeline.going_on(now))
    frames = []
    for lag in sample_lags(rng):
        frame = Painter(timeline, now - lag, style, play).paint()
        if light:
            spot = cursor.at(lag + behind_ms)
            drawing.spotlight(frame, spot, light, dimmed)
        interface.draw(frame)
        cursor.draw(frame, lag)
        frames.append(interface.finish(frame))
    labels = label_moment(timeline, now, style, play)
    if spins and _hides_spinner(cursor, style):
        labels.doubt_spinner()
    if light:
        labels.darken(cursor.at(behind_ms), light)
    return Clip(np.concatenate(frames, 2), labels)


def sample_clips(
    charts: list[Chart], count: int, rng: np.random.Generator
) -> Iterator[Clip]:
    """One after the other, since many of them together are large."""
    return islice(_endless_clips(charts, rng), count)


def covered_clips(count: int, rng: np.random.Generator) -> Iterator[Clip]:
    """Only moments when a note has just come up on a slider, mostly with HD.

    The border of the slider darkens where that of the note lights up, so in
    all they look like one note that is about to be due.
    """
    return islice(_endless_hard(COMES_UP, rng), count)


def stacked_clips(count: int, rng: np.random.Generator) -> Iterator[Clip]:
    """Only moments with notes that lie on one another, mostly with HD."""
    return islice(_endless_hard(ON_ONE_SPOT, rng), count)


def buried_clips(count: int, rng: np.random.Generator) -> Iterator[Clip]:
    """Only moments with notes below the bodies of sliders, mostly rings."""
    return islice(_endless_hard(BELOW_SLIDERS, rng), count)


@dataclass(frozen=True)
class _Hard:
    """Moments that are hard to read, and seldom drawn by chance."""

    families: dict[str, float]
    notes: Callable[[Chart], list[HitObject]]  # Those that it is about.
    left: tuple[float, float]  # Of the time that they stay.
    hidden: float = HARD_HIDDEN  # The share with HD.
    speeds: tuple[float, ...] = (1.0,)


COMES_UP = _Hard(COVERED_SHARES, _comes_up_on_slider, NEW)
BELOW_SLIDERS = _Hard(
    BURIED_SHARES, _comes_up_on_slider, BURIED, BURIED_HIDDEN
)
ON_ONE_SPOT = _Hard(
    STACK_SHARES, _stands_on_another, STACKED, speeds=(1.0, SPEEDS["DT"])
)


def _endless_hard(hard: _Hard, rng: np.random.Generator) -> Iterator[Clip]:
    while True:
        style = replace(sample_style(rng), hidden=rng.random() < hard.hidden)
        if rng.random() < BRIEF_SHARE:
            stay_ms = rng.uniform(*BRIEF_MS)
            style = replace(style, preempt=stay_ms, rate=SPEEDS["DT"])
        if rng.random() < PLAIN_SHARE:
            dark = np.zeros_like(style.background)
            style = replace(style, skin=Skin(), background=dark)
        families, shares = zip(*hard.families.items(), strict=True)
        family = str(rng.choice(families, p=shares))
        chart = practice_chart(family, rng, SECONDS_PER_CHART, HARD)
        chart = at_speed(chart, rng.choice(hard.speeds))
        timeline = Timeline(stacked(fit_chart(chart, style)))
        notes = hard.notes(timeline.chart)
        for _ in range(MOMENTS_PER_CHART if notes else 0):
            note = notes[rng.integers(len(notes))]
            now = note.start_ms - rng.uniform(*hard.left) * style.preempt
            yield chart_clip(timeline, style, rng, now)


def _endless_clips(
    charts: list[Chart], rng: np.random.Generator
) -> Iterator[Clip]:
    while True:
        if rng.random() < MENU_SHARE:
            for _ in range(MOMENTS_PER_CHART):
                yield menu_clip(rng)
            continue
        style = sample_style(rng)
        if rng.random() < ASIDE_SHARE:
            aside = rng.uniform(-ASIDE_PX, ASIDE_PX, 2)
            style = replace(style, shift=style.shift + aside)
        timeline = Timeline(sample_chart(charts, style, rng))
        notes = [o for o in timeline.chart.objects if o.kind != SPINNER]
        for _ in range(MOMENTS_PER_CHART):
            if notes and rng.random() < EDGE_SHARE:
                note = notes[rng.integers(len(notes))]
                now = note.start_ms - rng.uniform(0, 0.9) * style.preempt
                moved = _across_an_edge(note, style, rng)
                yield chart_clip(timeline, moved, rng, now)
            else:
                yield chart_clip(timeline, style, rng)
