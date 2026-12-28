"""The fixed SIMULATED exam every policy sits: jumps, streams, tech and more.

The whole live pipeline plays in a closed loop: pixels, detector, tracker,
pilot and performer, with uneven frames and delay. Practice charts use seeds
training never sees; the real charts are held out entirely.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from osu_vision.control.command import Schedule
from osu_vision.datasets.beatmap import Chart, load_archive
from osu_vision.datasets.library import (
    EXAM,
    LADDER,
    WORLD_CUP,
    Entry,
    entries,
    held_out,
    read,
)
from osu_vision.datasets.mods import split_mods, with_mods
from osu_vision.datasets.music import drum_onsets, song_onsets
from osu_vision.datasets.patterns import (
    EASY,
    HARD,
    Difficulty,
    Level,
    practice_chart,
)
from osu_vision.datasets.stacking import stacked
from osu_vision.datasets.style import Style, fit_chart, lab_style, sample_style
from osu_vision.learned.torch_player import TorchPlayer
from osu_vision.paths import BEATMAPS
from osu_vision.perception.perception import FLASHLIGHT, Eyes, Perception
from osu_vision.perception.rhythm import Rhythm
from osu_vision.perception.ring_network import load_eyes
from osu_vision.play.brain import Setup, seat
from osu_vision.simulation.game import Game
from osu_vision.simulation.session import CLOCK_MS, Delays, Moment, run
from osu_vision.simulation.shared_eyes import (
    Invitation,
    SharedEyes,
    take_seat,
)
from osu_vision.workers import worker_pool

EXAM_SEED = 990_000  # Training seeds stay far below.
# Fast, but still possible for a person before DT is added.
HARD_EXAM = replace(HARD, bpm=(160, 230))
HELD_OUT_ARCHIVE = "39804"


@dataclass(frozen=True)
class Case:
    """One chart to play.

    `source` is a family, a held-out difficulty, or #map of the library.
    """

    name: str
    source: str
    hard: bool = True
    approach_rate: float = 9.3
    circle_size: float = 4.0
    start_s: float = 0.0  # Real charts only.
    other_skin: bool = False
    mods: str = ""
    # What a real chart gets in place of its own values.
    own_values: tuple[tuple[str, float], ...] = ()
    # Of a generated chart, in place of what `hard` stands for.
    level: Level | None = None
    turn: int = 0  # Another number draws another chart of the same kind.
    whole: bool = False  # Of a real chart, instead of an excerpt.


@dataclass(frozen=True)
class Rig:
    """How the policy is connected to the simulated game."""

    checkpoint: Path
    rings: Path | None = None
    player: Path | None = None  # Without one, written rules play.
    seed: int = 0
    seconds: float = 20.0
    delays: Delays = field(default_factory=Delays)
    rhythm: str = "off"  # Or "notes", or "sound".
    sound_late_ms: float = 25.0  # Unknown to the policy.
    # How early it presses: about right for the delays above, as the tool is
    # for a real computer. It does not look for them, which the tool does only
    # when it is far off.
    lead_ms: float = 17.0
    device: str = "cpu"
    # Every chart is judged this strictly, whatever its own values are.
    overall_difficulty: float = 10.0
    drain_rate: float = 10.0


CASES = (
    Case("jump", "jump"),
    Case("jump easy", "jump", False, 8, 3.5),
    Case("jump AR10.3", "jump", True, 10.3),
    Case("jump CS6", "jump", True, 9.3, 6),
    Case("jump CS8", "jump", True, 9.3, 8),
    Case("jump CS10", "jump", True, 9.3, 10),
    Case("mixed CS10", "mixed", False, 8, 10),
    Case("stream", "stream"),
    Case("stream easy", "stream", False, 8, 4),
    Case("tech", "tech"),
    Case("tech easy", "tech", False, 8, 4),
    Case("stack", "stack"),
    Case("slider", "slider"),
    Case("slider easy", "slider", False, 7, 4),
    Case("mixed", "mixed"),
    Case("mixed AR11", "mixed", True, 11),
    Case("mixed easy AR5", "mixed", False, 5, 4),
    Case("mixed easy AR2", "mixed", False, 2, 3),
    Case("mixed skin A", "mixed", other_skin=True),
    Case("mixed skin B", "jump", other_skin=True),
    Case("mixed skin C", "tech", other_skin=True),
    Case("real Another", "[Another]", True, 9, 4, 90),
    Case("real Another late", "[Another]", True, 9, 4, 160),
    Case("real 4DIM", "[FOUR DIMENSIONS]", True, 9, 4, 90),
    Case("real 4DIM late", "[FOUR DIMENSIONS]", True, 9, 4, 180),
    Case("HD jump", "jump", mods="HD"),
    Case("HD stream", "stream", mods="HD"),
    Case("HD tech", "tech", mods="HD"),
    Case("HD easy", "mixed", False, 8, 4, mods="HD"),
    Case("HD 4DIM", "[FOUR DIMENSIONS]", True, 9, 4, 90, mods="HD"),
    Case("HR mixed", "mixed", True, 9, 4, mods="HR"),
    Case("HR 4DIM", "[FOUR DIMENSIONS]", True, 9, 4, 90, mods="HR"),
    Case("DT easy", "mixed", False, 9, 4, mods="DT"),
    Case("DT jump", "jump", False, 9, 4, mods="DT"),
    Case("DT 4DIM", "[FOUR DIMENSIONS]", True, 9, 4, 90, mods="DT"),
    Case("HT mixed", "mixed", True, 9, 4, mods="HT"),
    Case("EZ mixed", "mixed", True, 9, 4, mods="EZ"),
    Case("EZ 4DIM", "[FOUR DIMENSIONS]", True, 9, 4, 90, mods="EZ"),
    Case("HDHR mixed", "mixed", True, 9, 4, mods="HDHR"),
    Case("HDDT easy", "mixed", False, 9, 4, mods="HDDT"),
    # Speed mods reach past the ends of the scales: notes stay for 2400 ms at
    # AR 0 with HT, and OD 10 leaves only 13 ms with DT.
    Case("HT AR0", "mixed", False, 0, 3, mods="HT"),
    Case("HDHT AR0", "mixed", False, 0, 3, mods="HDHT"),
    Case("EZHT 4DIM", "[FOUR DIMENSIONS]", True, 9, 4, 90, mods="EZHT"),
    Case("HRDT mixed", "mixed", False, 9, 4, mods="HRDT"),
    Case("HRDT 4DIM", "[FOUR DIMENSIONS]", True, 9, 4, 90, mods="HRDT"),
    Case("HDHRDT mixed", "mixed", False, 9, 4, mods="HDHRDT"),
    Case("FL jump", "jump", False, 9, 4, mods="FL"),
    Case("FL stream", "stream", True, 9, 4, mods="FL"),
    Case("FL mixed", "mixed", True, 9, 4, mods="FL"),
    Case("FL 4DIM", "[FOUR DIMENSIONS]", True, 9, 4, 90, mods="FL"),
    Case("extreme slider", "extreme slider"),
    Case("extreme slider easy", "extreme slider", False, 7, 4),
)


LIBRARY_MODS = "HD", "HR", "DT"  # In turn, on top of a run without any.


def library_cases() -> tuple[Case, ...]:
    """Real charts of every difficulty, each once as it is and once modded."""
    listed = entries(EXAM)
    return tuple(
        Case(
            f"{entry.stars:.1f} {entry.name[:24]}{'+' + mods if mods else ''}",
            f"#{entry.map}",
            mods=mods,
        )
        for index, entry in enumerate(listed)
        for mods in ("", LIBRARY_MODS[index % len(LIBRARY_MODS)])
    )


def _as_listed(part: str) -> tuple[Case, ...]:
    return tuple(
        Case(
            f"{entry.stars:.1f} {entry.name[:24]} {entry.mods}".rstrip(),
            f"#{entry.map}",
            mods=entry.mods,
        )
        for entry in entries(part)
    )


def world_cup_cases() -> tuple[Case, ...]:
    """What the best human players were asked, once each."""
    return _as_listed(WORLD_CUP)


def ladder_cases() -> tuple[Case, ...]:
    """As many games at 9 stars as at 14: where does the player give in?"""
    return _as_listed(LADDER)


ALL_MODS = tuple(
    hidden + size + speed + light
    for hidden in ("", "HD")
    for size in ("", "HR", "EZ")
    for speed in ("", "DT", "HT")
    for light in ("", "FL")
)
APPROACH_RATES = 0.0, 3.0, 5.0, 7.0, 9.0, 10.0, 11.0
CIRCLE_SIZES = 2.0, 3.0, 5.0, 6.0, 7.0, 8.0, 10.0


def _spread(count: int) -> tuple[Entry, ...]:
    """World Cup charts from the easiest to the hardest."""
    listed = sorted(entries(WORLD_CUP), key=lambda entry: entry.stars)
    return tuple(
        listed[i * (len(listed) - 1) // (count - 1)] for i in range(count)
    )


def mod_cases() -> tuple[Case, ...]:
    """Every combination of mods on the same charts: stars do not tell how
    hard a chart is to read."""
    return tuple(
        Case(
            f"{entry.stars:.1f} {entry.name[:24]} {mods}".rstrip(),
            f"#{entry.map}",
            mods=mods,
        )
        for mods in ALL_MODS
        for entry in _spread(3)
    )


def value_cases() -> tuple[Case, ...]:
    """The same charts at other approach rates and circle sizes."""
    values = [{"approach_rate": rate} for rate in APPROACH_RATES]
    values += [{"circle_size": size} for size in CIRCLE_SIZES]
    return tuple(
        Case(
            " ".join(
                (entry.name[:24], *(f"{k} {v:g}" for k, v in own.items()))
            ),
            f"#{entry.map}",
            own_values=tuple(own.items()),
        )
        for own in values
        for entry in _spread(3)
    )


STREAM_GAPS_MS = 42, 33, 25, 20, 15  # The last one is 1000 BPM.
STREAM_STEPS_PX = {"close": (5.0, 15.0), "wide": (20.0, 40.0)}


def stream_cases() -> tuple[Case, ...]:
    """Streams up to speeds that nobody has mapped."""
    return tuple(
        Case(
            f"stream {gap} ms {name} {mods} {turn}".replace("  ", " "),
            "stream",
            approach_rate=10.0,
            mods=mods,
            level=Level(
                (15_000 / gap, 15_000 / gap), (60, 180), steps, (90, 200)
            ),
            turn=turn,
        )
        for gap in STREAM_GAPS_MS
        for name, steps in STREAM_STEPS_PX.items()
        for mods in ("", "HD")
        for turn in (1, 2, 3)
    )


def slider_cases() -> tuple[Case, ...]:
    """Sliders to follow for long, for which the dots count."""
    asked = product(
        ("maze", "extreme slider", "slider"),
        ("", "HD", "HR", "DT"),
        (3.0, 4.0, 5.0),
        (True, False),
    )
    return tuple(
        Case(
            f"{kind} CS{size:g} {'fast' if hard else 'slow'} {mods}".rstrip(),
            kind,
            hard,
            circle_size=size,
            mods=mods,
            turn=turn,
        )
        for turn, (kind, mods, size, hard) in enumerate(asked, 1)
    )


def pile_cases() -> tuple[Case, ...]:
    """Notes exactly on each other, which only their fading tells apart."""
    generated = [
        Case(
            f"{kind} AR{rate:g} {'fast' if hard else 'slow'} {mods}".rstrip(),
            kind,
            hard,
            rate,
            mods=mods,
        )
        for kind in ("pile", "uneven pile")
        for mods in ("", "HD", "HDHR", "HDDT")
        # HR makes these 1.4 times as high, but not higher than 10.
        for rate in ((5.0, 6.0, 7.0) if "HR" in mods else (8.0, 9.0, 9.8))
        for hard in (True, False)
    ]
    real = [
        Case(
            f"{entry.stars:.1f} {entry.name[:24]} HD",
            f"#{entry.map}",
            mods="HD",
            own_values=(("stack_leniency", 0.0),),
        )
        for entry in entries(EXAM)
    ]
    return (*generated, *real)


def _chart(case: Case, rig: Rig, rng: np.random.Generator) -> Chart:
    chart = _notes(case, rig, rng)
    if not case.source.startswith("#"):  # Those keep their own values.
        chart = replace(
            chart,
            overall_difficulty=rig.overall_difficulty,
            drain_rate=rig.drain_rate,
        )
    return with_mods(replace(chart, **dict(case.own_values)), case.mods)


def _from_library(case: Case, rig: Rig, rng: np.random.Generator) -> Chart:
    """An excerpt that starts anywhere but in the last seconds, or all."""
    chart = read(held_out(int(case.source[1:])))
    if case.whole:
        return chart
    times = np.array([obj.start_ms for obj in chart.objects])
    latest = max(times[0], times[-1] - 1000 * rig.seconds)
    start = rng.choice(times[times <= latest])
    chosen = [
        obj
        for obj in chart.objects
        if start <= obj.start_ms < start + 1000 * rig.seconds
    ]
    return replace(chart, objects=chosen)


def _notes(case: Case, rig: Rig, rng: np.random.Generator) -> Chart:
    if case.source.startswith("#"):
        return _from_library(case, rig, rng)
    difficulty = Difficulty(case.approach_rate, case.circle_size)
    if not case.source.startswith("["):
        level = case.level or (HARD_EXAM if case.hard else EASY)
        return practice_chart(case.source, rng, rig.seconds, level, difficulty)
    archive = load_archive(BEATMAPS / f"{HELD_OUT_ARCHIVE}.osz")
    chart = next(c for c in archive if case.source in c.name)
    start = chart.objects[0].start_ms + 1000 * case.start_s
    chosen = [
        obj
        for obj in chart.objects
        if start <= obj.start_ms < start + 1000 * rig.seconds
    ]
    return replace(chart, objects=chosen)


def _style(case: Case, chart: Chart, rng: np.random.Generator) -> Style:
    hidden = "HD" in split_mods(case.mods)
    if not case.other_skin:
        return replace(lab_style(rng, chart), hidden=hidden)
    return replace(
        sample_style(rng),
        preempt=chart.preempt_ms,
        osu_radius=chart.radius,
        hidden=hidden,
    )


class _Sound:
    """What a loopback recording would hear: the song and own hit sounds."""

    def __init__(self, case: Case, chart: Chart, rig: Rig, rng):
        if case.source.startswith("["):
            archive = BEATMAPS / f"{HELD_OUT_ARCHIVE}.osz"
            self._onsets = song_onsets(archive)
        else:
            self._onsets = drum_onsets(chart.beat_ms, rig.seconds, rng)
        self._late_ms = rig.sound_late_ms
        self._hits: list[float] = []
        self._loud = float(np.quantile(self._onsets.strengths, 0.98))
        self._heard_ms = -np.inf

    def hit(self, now: float) -> None:
        self._hits.append(now)

    def until(self, now: float):
        """Times and strengths since the last call, by the capture clock."""
        begin = self._heard_ms if np.isfinite(self._heard_ms) else now - 500
        self._heard_ms = now
        late = self._late_ms
        times, strengths = self._onsets.between(begin - late, now - late)
        own = np.array([h for h in self._hits if begin <= h + late < now])
        self._hits = [h for h in self._hits if h + late >= now]
        return (
            np.concatenate([times, own]) + late,
            np.concatenate([strengths, np.full(len(own), self._loud)]),
        )


@dataclass
class Table:
    """One game with a policy sitting in front of it."""

    chart: Chart
    game: Game
    sound: _Sound | None

    @classmethod
    def set_up(cls, case: Case, rig: Rig) -> Table:
        # The place on the paper, or the map, decides what is drawn.
        number = CASES.index(case) if case in CASES else len(CASES)
        if case.source.startswith("#"):
            number = int(case.source[1:])
        drawn = (EXAM_SEED + rig.seed, number)
        rng = np.random.default_rng(
            (*drawn, case.turn) if case.turn else drawn
        )
        chart = _chart(case, rig, rng)
        style = _style(case, chart, rng)
        chart = stacked(fit_chart(chart, style))
        game = Game(chart, style, rng, "FL" in split_mods(case.mods))
        hears = rig.rhythm == "sound"
        return cls(
            chart, game, _Sound(case, chart, rig, rng) if hears else None
        )


def play(case: Case, rig: Rig, eyes: Eyes | None = None) -> dict:
    """Let the policy play one case and return the judged result."""
    rhythm = Rhythm(by_notes=rig.rhythm == "notes")
    flashlight = "FL" in split_mods(case.mods)
    eyes = eyes or load_eyes(rig.checkpoint, rig.rings, rig.device)
    tracking = FLASHLIGHT if flashlight else None
    perception = Perception(eyes, rhythm, tracking)
    learned = TorchPlayer(rig.player) if rig.player else None
    pilot, look = seat(perception, Setup(flashlight, rig.lead_ms), learned)
    table = Table.set_up(case, rig)
    game, sound = table.game, table.sound

    def decide(moment: Moment) -> Schedule:
        if sound:
            times, strengths = sound.until(moment.now_ms)
            perception.listen(times + CLOCK_MS, strengths)
        frame = game.frame(moment.now_ms)
        seen = partial(look, frame, moment.captured_ms)
        return pilot.plan(moment.captured_ms, seen, moment.reaction_ms)

    rng = np.random.default_rng(rig.seed)
    run(game, rig.delays, rng, decide, sound.hit if sound else None)
    return {
        "case": case.name,
        **game.report(),
        "beat_trusted": perception.rhythm.trusted,
    }


_eyes: Eyes | None = None  # Of this process, once it has taken a seat.


def _sit_down(invitation: Invitation) -> None:
    global _eyes
    _eyes = take_seat(invitation)


def _play_job(job: tuple[Case, Rig]) -> dict:
    return play(*job, eyes=_eyes)


def sit(cases, rig: Rig, workers: int) -> Iterator[dict]:
    """Play every case, several at a time with the same networks."""
    networks = rig.checkpoint, rig.rings, rig.device
    with (
        SharedEyes(*networks, workers) as shared,
        worker_pool(workers, _sit_down, shared.invitation) as pool,
    ):
        yield from pool.map(_play_job, [(case, rig) for case in cases])
