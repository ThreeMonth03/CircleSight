"""Lessons for the player: SIMULATED games with a teacher looking on.

Sometimes the teacher plays with unsteady hands, sometimes the player itself.
Whoever plays, the teacher shows at every picture what it would do from there.
So the player learns from its own mistakes, which no perfect game contains.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path

import numpy as np

from osu_vision.control.command import Command, Schedule
from osu_vision.datasets.beatmap import SPINNER, Chart, approach_rate_for
from osu_vision.datasets.clips import FAMILY_SHARES
from osu_vision.datasets.library import draw
from osu_vision.datasets.mods import at_speed, split_mods, with_mods
from osu_vision.datasets.patterns import (
    EASY,
    HARD,
    OWN_LEVEL,
    PAIRS,
    Difficulty,
    Level,
    practice_chart,
    with_dots,
    with_doubles,
    with_spinner,
)
from osu_vision.datasets.stacking import perhaps_unshifted, stacked
from osu_vision.datasets.style import Style, fit_chart, lab_style, sample_style
from osu_vision.learned.answer import (
    FARTHEST_MS,
    KNOT_MS,
    KNOTS,
    LENGTH_MS,
    NOTED,
    carry_out,
)
from osu_vision.learned.journal import Journal
from osu_vision.learned.situation import Situation
from osu_vision.learned.torch_player import TorchPlayer
from osu_vision.perception.perception import FLASHLIGHT, Eyes, Perception
from osu_vision.simulation.game import Game
from osu_vision.simulation.session import Delays, Moment, run
from osu_vision.simulation.shared_eyes import Invitation, take_seat
from osu_vision.training.mistakes import (
    Place,
    around,
    draw_place,
    note_down,
    places_lost,
)
from osu_vision.training.teacher import Shake, Slip, Teacher, UnsteadyHands

SHOWN_MS = 100  # So far ahead the teacher shows every command.
FEWEST_NOTES = 4
SECONDS = 8, 16
# The rest is generated. Every version since v7 practised more patterns and
# fewer real maps, and missed more in those of 9 to 15 stars with HD.
LIBRARY_SHARE, SLOW_LIBRARY_SHARE = 0.75, 0.4
OWN_SKIN_SHARE = 0.7
STEADY_SHARE = 0.15  # Of the games of the teacher.
RATES = 30, 45, 45, 45, 60, 80, 120  # Pictures per second.
# The rest runs as unevenly as the first real plays of a hard map did, where
# the game left little of the computer to the player, or somewhat worse. The
# player missed 14 times as often at a speed below all it had practised.
SMOOTH_SHARE = 0.4
BUSY_RATES = 25.0, 40.0
SPINNER_SHARE = 0.12  # Of the games; few charts have one.
# Of the games: places where the player lost a note in the rounds before.
REVIEW_SHARE = 0.35
# Few maps have double taps, but where they do each one breaks the combo. A
# player that met them only by themselves pressed once for two in a real map.
DOUBLED_SHARE = 0.15
# Of the games: sliders that run at the same time, which only 40 of 2500 maps
# have.
OVERLAP_SHARE = 0.06
# Of the games that are not slow: excerpts of real maps with HD where notes
# follow on one spot as fast as streams do. Two in three combos of 9 to 15
# stars broke there, and by chance only 4 games in 100 have such notes.
STACKED_SHARE = 0.15
STACK_GAPS_MS, STACK_STAY_MS, STACK_SPOT = (
    (25.0, 65.0),
    560.0,
    0.6,
)  # In radii.
FEWEST_STACKED, STACK_TRIES = 6, 80
STACK_MODS = "HD", "HDHR", "HDDT", "HDHRDT"
DOTTED_SHARE = 0.25  # Charts whose sliders all get dots.
# Each kind of mod is drawn by itself, so that every combination comes up.
# Stacks and lingering notes always have HD, which makes it half of all games.
HIDDEN_CHANCE, FLASHLIGHT_CHANCE = 0.42, 0.12
SIZES = {"": 0.45, "HR": 0.35, "EZ": 0.2}
SPEEDS = {"": 0.45, "DT": 0.35, "HT": 0.2}
CALM_SPEEDS = {"": 0.7, "HT": 0.3}
# Some charts get values that no mod would give them, up to those of OD 10
# and AR 10 with DT, and down to AR 0 with HT, which shows notes for 2400 ms.
OWN_VALUES_SHARE = 0.4
HIGHEST_RATE, HARSHEST = 11.0, 11.1
# The most notes at once, drawn for each chart. At the slowest the exam has 14
# to 29 in most places and 40 in some, and with 18 at most none of its maps
# could be practised as it asks them.
MOST_AT_ONCE, SLOWEST_PREEMPT_MS = (18, 40), 2400.0
# Only one chart in a hundred has 12 stars or more with its own values. Some
# are hurried, up to the speed that DT can be set to and to streams as fast as
# the fastest that people play.
HURRIED_SHARE = 0.3
TOP_SPEED, SHORTEST_GAP_MS = 2.0, 42.0
# Streams that nobody has mapped, of up to 1000 BPM: a note every 15 ms. Or
# only two notes, up to 10 ms apart, which some maps do have.
RUSH_SHARE, RUSHED_PAIRS = 0.1, 0.5
RUSH = Level((320, 1000), (60, 180), (4, 40), (90, 200))
RUSH_RATES = 9.5, 11.0  # Slower streams would bury each other,
PAIR_RATES = 5.0, 11.0  # but pairs do not.
# Few charts of the library are slow, but people play many that are.
SLOW_SHARE = 0.3
SLOW_FAMILIES = {
    "jump": 0.15,
    "slider": 0.4,
    "extreme slider": 0.08,
    "maze": 0.05,
    "mixed": 0.17,
    "tech": 0.1,
    "stack": 0.05,
}
SLOW_PREEMPT_MS = 690.0
# Of the slow games: real maps with HD whose notes stay for longer than this,
# as at AR 3 and far below. By chance hardly any of them is crowded.
LINGERING_SHARE, LINGERING_MS = 0.25, 1400.0
LINGERING_MODS = "HD", "HDHR", "HDHT", "HDEZ"
CALM = Level((65, 140), (50, 200), (12, 30), (60, 200))

Arrays = dict[str, np.ndarray]


@dataclass(frozen=True)
class Job:
    """Games for one file, made by one worker."""

    output: Path
    part: str  # Of the library.
    seed: tuple[int, ...]
    pictures: int  # At least so many.
    player: Path | None = None  # Without one, only the teacher plays.
    player_share: float = 0.0  # Of the games.
    review: tuple[Path, ...] = ()  # Lessons whose mistakes are practised.


@dataclass(frozen=True)
class Page:
    """One picture, and what the teacher showed from there."""

    when: float
    table: np.ndarray
    own: np.ndarray
    path: np.ndarray  # [KNOTS, 2] pixels from where the cursor is.
    press: np.ndarray  # [NOTED] ms after the picture, or -1: not that soon.
    keys: np.ndarray  # [KNOTS] whether a key is held.


def write_down(
    shown: list[Command], captured_ms: float, begin_ms: int, journal: Journal
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What the player should have answered: path, presses and keys."""
    here, seen = journal.position, journal.count
    knots = [shown[KNOT_MS * (k + 1) - 1] for k in range(KNOTS)]
    path = [[k.x - here.real, k.y - here.imag] for k in knots]
    times = []
    for tick, command in enumerate(shown, begin_ms):
        if command.pressed and command.press != seen:
            seen = command.press
            times.append(tick - captured_ms)
    times = [time for time in times if time < FARTHEST_MS][:NOTED]
    times += [-1.0] * (NOTED - len(times))
    return (
        np.array(path, np.float32),
        np.array(times, np.float32),
        np.array([k.pressed for k in knots], np.float32),
    )


class Lesson:
    """Decides for one game, and writes down every picture of it."""

    def __init__(
        self,
        game: Game,
        eyes: Eyes,
        rng: np.random.Generator,
        player: TorchPlayer | None,
    ):
        dark = game.light is not None
        self.pages: list[Page] = []
        self.slips_ms: list[float] = []  # By the clock of the game.
        self._game = game
        self._perception = Perception(
            eyes, tracking=FLASHLIGHT if dark else None
        )
        self._teacher = Teacher(game, dark)
        self._situation = Situation(dark)
        self._mind = player.begin() if player else None
        steady = rng.random() < STEADY_SHARE
        self._hands = None if steady else UnsteadyHands(Shake(), rng)
        self._slip = Slip(rng)

    def decide(self, moment: Moment) -> Schedule:
        captured, journal = moment.captured_ms, self._situation.journal
        begin, _ = journal.settle(math.ceil(captured + moment.reaction_ms))
        self._teacher.take_up(moment, begin, journal)
        frame = self._game.frame(moment.now_ms)
        reading = self._perception.read(frame, captured)
        table, own = self._situation.read(captured, begin, reading)
        shown = self._teacher.show(begin, SHOWN_MS)
        answer = write_down(shown, captured, begin, journal)
        self.pages.append(Page(captured, table, own, *answer))
        told = self._mind(captured, table, own) if self._mind else None
        slipped = self._slip.carry_out(self._teacher, begin, LENGTH_MS)
        if slipped:
            self.slips_ms.append(moment.now_ms)
            commands = slipped
        elif told:
            commands = carry_out(told, captured, begin, journal)
        elif self._hands:
            commands = self._hands.carry_out(self._teacher, begin, LENGTH_MS)
        else:
            commands = shown[:LENGTH_MS]
        plan = Schedule(begin, commands)
        journal.promise(plan)
        return plan


def _excerpt(chart: Chart, seconds: float, rng: np.random.Generator) -> Chart:
    times = np.array([obj.start_ms for obj in chart.objects])
    latest = max(times[0], times[-1] - 1000 * seconds)
    start = rng.choice(times[times <= latest])
    until = start + 1000 * seconds
    chosen = [obj for obj in chart.objects if start <= obj.start_ms < until]
    return replace(chart, objects=chosen)


def _real_chart(part: str, slow: bool, rng: np.random.Generator) -> Chart:
    chart = draw(part, 1, rng)[0]
    for _ in range(60 if slow else 0):
        if chart.preempt_ms >= SLOW_PREEMPT_MS:
            break
        chart = draw(part, 1, rng)[0]
    return _excerpt(chart, rng.uniform(*SECONDS), rng)


def notes_on_stacks(chart: Chart) -> int:
    """How many follow another on its spot as fast as in a stream."""
    first, last = STACK_GAPS_MS
    return sum(
        first < after.start_ms - before.start_ms < last
        and SPINNER not in (before.kind, after.kind)
        and math.hypot(after.x - before.x, after.y - before.y)
        < STACK_SPOT * chart.radius
        for before, after in pairwise(chart.objects)
    )


def stacked_chart(part: str, rng: np.random.Generator) -> tuple[Chart, str]:
    """An excerpt with quick stacks, and mods that hide them."""
    for _ in range(STACK_TRIES):
        whole, mods = draw(part, 1, rng)[0], str(rng.choice(STACK_MODS))
        played = with_mods(whole, mods)
        if (
            played.preempt_ms < STACK_STAY_MS
            and notes_on_stacks(played) >= FEWEST_STACKED
        ):
            for _ in range(4):
                chart = _excerpt(whole, rng.uniform(*SECONDS), rng)
                if notes_on_stacks(with_mods(chart, mods)) >= FEWEST_STACKED:
                    return chart, mods
    return _real_chart(part, False, rng), "HD"


def _usual_chart(part: str, slow: bool, rng: np.random.Generator) -> Chart:
    """A real chart, one with sliders that overlap, or any other."""
    if rng.random() < OVERLAP_SHARE:
        return _generated_chart(slow, rng, "overlap")
    if rng.random() < (SLOW_LIBRARY_SHARE if slow else LIBRARY_SHARE):
        return _real_chart(part, slow, rng)
    return _generated_chart(slow, rng)


def _generated_chart(
    slow: bool, rng: np.random.Generator, family: str = ""
) -> Chart:
    """A chart of this family, or of any."""
    if not family:
        shares = SLOW_FAMILIES if slow else FAMILY_SHARES
        chances = np.array(list(shares.values()))
        family = str(rng.choice(list(shares), p=chances / chances.sum()))
    any_rate, any_size = rng.random() < 0.3, rng.random() < 0.2
    rates = (1, 8.5) if slow else (0, 10.3) if any_rate else (8, 10)
    difficulty = Difficulty(
        float(rng.uniform(*rates)),
        float(rng.uniform(*((2, 10) if any_size else (3, 5.5)))),
    )
    level = CALM if slow else EASY if rng.random() < 0.4 else HARD
    level = OWN_LEVEL.get(family, level)
    seconds = rng.uniform(*SECONDS)
    return practice_chart(family, rng, seconds, level, difficulty)


def rush(rng: np.random.Generator) -> Chart:
    """Notes that follow faster than people play them, up to the limit."""
    family, level, rates = (
        ("pair", PAIRS, PAIR_RATES)
        if rng.random() < RUSHED_PAIRS
        else ("stream", RUSH, RUSH_RATES)
    )
    difficulty = Difficulty(
        float(rng.uniform(*rates)), float(rng.uniform(3, 5.5))
    )
    seconds = rng.uniform(*SECONDS)
    return practice_chart(family, rng, seconds, level, difficulty)


def draw_mods(rng: np.random.Generator, calm: bool = False) -> str:
    """Any mods that go together; calm charts are not made faster."""
    hidden = "HD" if rng.random() < HIDDEN_CHANCE else ""
    dark = "FL" if rng.random() < FLASHLIGHT_CHANCE else ""
    size, speed = (
        str(rng.choice(list(chances), p=list(chances.values())))
        for chances in (SIZES, CALM_SPEEDS if calm else SPEEDS)
    )
    return hidden + size + speed + dark


def longest_stay_ms(chart: Chart, most: int) -> float:
    """So long that no more than this many notes are there at once."""
    times = np.array([obj.start_ms for obj in chart.objects])
    return float(min([SLOWEST_PREEMPT_MS, *(times[most:] - times[:-most])]))


def perhaps_own_values(chart: Chart, rng: np.random.Generator) -> Chart:
    if rng.random() < OWN_VALUES_SHARE:
        return with_own_values(chart, rng)
    return chart


def with_own_values(chart: Chart, rng: np.random.Generator) -> Chart:
    """AR, CS and OD as somebody might set them, each by itself."""
    most = int(rng.integers(*MOST_AT_ONCE, endpoint=True))
    longest = longest_stay_ms(chart, most)
    slowest = min(approach_rate_for(longest), HIGHEST_RATE)
    largest = 10.0 if rng.random() < 0.15 else 7.0
    window = 80 - 6 * rng.uniform(4, HARSHEST)  # In real milliseconds.
    return replace(
        chart,
        approach_rate=float(rng.uniform(slowest, HIGHEST_RATE)),
        circle_size=float(rng.uniform(2, largest)),
        overall_difficulty=float(80 - window * chart.clock_rate) / 6,
    )


def hurried(chart: Chart, rng: np.random.Generator) -> Chart:
    """Faster by any amount that still can be played."""
    gaps = np.diff([obj.start_ms for obj in chart.objects])
    streams = float(np.percentile(gaps[gaps > 1], 10)) if gaps.any() else 0.0
    most = min(TOP_SPEED / chart.clock_rate, streams / SHORTEST_GAP_MS)
    return at_speed(chart, float(rng.uniform(1, most))) if most > 1 else chart


def lingering(chart: Chart, rng: np.random.Generator) -> Chart:
    """The same notes, each in sight for as long as the screen has room."""
    longest = longest_stay_ms(chart, MOST_AT_ONCE[1])
    stay_ms = float(rng.uniform(min(LINGERING_MS, longest), longest))
    return replace(chart, approach_rate=approach_rate_for(stay_ms))


def _keep(chart: Chart, _: np.random.Generator) -> Chart:
    return chart


@dataclass(frozen=True)
class _Drawn:
    chart: Chart
    mods: str
    # What to do about its AR, CS and OD once the mods are applied.
    values: Callable[[Chart, np.random.Generator], Chart]


def _quick_chart(part: str, rng: np.random.Generator) -> _Drawn:
    if rng.random() < RUSH_SHARE:
        mods = "HD" if rng.random() < HIDDEN_CHANCE else ""
        return _Drawn(rush(rng), mods, perhaps_own_values)
    if rng.random() < STACKED_SHARE:
        return _Drawn(*stacked_chart(part, rng), _keep)
    chart = _usual_chart(part, False, rng)
    return _Drawn(chart, draw_mods(rng), perhaps_own_values)


def _slow_chart(part: str, calm: bool, rng: np.random.Generator) -> _Drawn:
    if rng.random() < LINGERING_SHARE:
        mods = str(rng.choice(LINGERING_MODS))
        return _Drawn(_real_chart(part, False, rng), mods, lingering)
    chart = _usual_chart(part, True, rng)
    return _Drawn(chart, draw_mods(rng, calm), perhaps_own_values)


@dataclass(frozen=True)
class Piece:
    """What is played, before it gets a look."""

    chart: Chart
    mods: str


def sample_piece(part: str, rng: np.random.Generator) -> Piece:
    """Any map and mods that the player may meet."""
    slow = rng.random() < SLOW_SHARE
    calm = slow and rng.random() < 0.5
    drawn = _slow_chart(part, calm, rng) if slow else _quick_chart(part, rng)
    chart, mods = drawn.chart, drawn.mods
    if rng.random() < SPINNER_SHARE:
        chart = with_spinner(chart, rng)
    if rng.random() < DOTTED_SHARE:
        chart = with_dots(chart, rng)
    chart = with_mods(chart, mods)
    if not calm and rng.random() < HURRIED_SHARE:
        chart = hurried(chart, rng)
    chart = drawn.values(chart, rng)
    if not calm and rng.random() < DOUBLED_SHARE:
        chart = with_doubles(chart, rng)
    return Piece(perhaps_unshifted(chart, rng), mods)


def set_up(piece: Piece, rng: np.random.Generator) -> Game:
    """A game of it, in any look."""
    chart, names = piece.chart, split_mods(piece.mods)
    style = _look(chart, rng)
    style = replace(style, hidden="HD" in names)
    return Game(stacked(fit_chart(chart, style)), style, rng, "FL" in names)


def _look(chart: Chart, rng: np.random.Generator) -> Style:
    if rng.random() < OWN_SKIN_SHARE:
        return lab_style(rng, chart)
    return replace(
        sample_style(rng), preempt=chart.preempt_ms, osu_radius=chart.radius
    )


def sample_delays(rng: np.random.Generator) -> Delays:
    """A computer with time to spare, or one that is busy with the game."""
    if rng.random() < SMOOTH_SHARE:
        return Delays(
            fps=float(rng.choice(RATES)),
            screen_more_ms=float(rng.uniform(0, 5)),
        )
    return Delays(
        fps=float(rng.uniform(*BUSY_RATES)),
        jitter_ms=float(rng.uniform(4, 14)),
        screen_more_ms=float(rng.uniform(4, 12)),
        wait_ms=float(rng.uniform(20, 50)),
        think_ms=float(rng.uniform(17, 32)),
        think_jitter_ms=float(rng.uniform(2, 6)),
    )


def review(place: Place, rng: np.random.Generator) -> Piece:
    """The place where a note was lost, and what leads there."""
    piece = sample_piece(place.part, np.random.default_rng(place.seed))
    return replace(piece, chart=around(piece.chart, place.at_ms, rng))


def _to_review(job: Job, seed: tuple[int, ...]) -> Place | None:
    rng = np.random.default_rng((*seed, 1))
    if job.review and rng.random() < REVIEW_SHARE:
        return draw_place(job.review, rng)
    return None


@dataclass(frozen=True)
class _Played:
    pages: list[Page]
    lost: list[Place]


def _games(job: Job, eyes: Eyes) -> Iterator[_Played]:
    player = TorchPlayer(job.player) if job.player else None
    number = 0
    while True:
        seed = (*job.seed, number)
        rng = np.random.default_rng(seed)
        number += 1
        place = _to_review(job, seed)
        # The seed alone draws the piece, so that it can be reviewed later.
        piece = review(place, rng) if place else sample_piece(job.part, rng)
        if len(piece.chart.objects) < FEWEST_NOTES:
            continue
        game = set_up(piece, rng)
        plays = player if rng.random() < job.player_share else None
        lesson = Lesson(game, eyes, rng, plays)
        run(game, sample_delays(rng), rng, lesson.decide)
        lost = []
        if plays:
            lost = places_lost(game.chart, game.results, lesson.slips_ms)
        # What is lost in a review is kept for the next rounds.
        home = place or Place(job.part, seed, 0.0)
        yield _Played(
            lesson.pages, [replace(home, at_ms=at_ms) for at_ms in lost]
        )


_eyes: Eyes | None = None  # Of this process, once it has taken a seat.


def sit_down(invitation: Invitation) -> None:
    global _eyes
    _eyes = take_seat(invitation)


def make(job: Job) -> Path:
    """Fill one file. It is complete or absent."""
    assert _eyes is not None
    games, lost, count = [], [], 0
    for played in _games(job, _eyes):
        games.append(played.pages)
        lost += played.lost
        count += len(played.pages)
        if count >= job.pictures:
            break
    pages = [page for game in games for page in game]
    arrays = {
        name: np.stack([getattr(page, name) for page in pages])
        for name in Page.__dataclass_fields__
    }
    arrays["length"] = np.array([len(game) for game in games])
    job.output.parent.mkdir(parents=True, exist_ok=True)
    note_down(job.output, lost)
    partial = job.output.with_suffix(".partial")
    with partial.open("wb") as target:
        np.savez(target, allow_pickle=False, **arrays)
    partial.replace(job.output)
    return job.output


def make_all(pool, jobs: Iterable[Job], stopped: Callable[[], bool]) -> bool:
    """Make what is not there yet; return False when asked to stop."""
    missing = [job for job in jobs if not job.output.is_file()]
    waiting = [pool.submit(make, job) for job in missing]
    for work in waiting:
        work.result()
        if stopped():
            for other in waiting:
                other.cancel()
            return False
    return True
