"""The SIMULATED exam that decides which of two players is better.

Every group asks one thing and is reported by itself. One mean over all of
them would hide what matters: Flashlight loses more notes than everything
else together. No song here is ever trained on, and songs are played whole.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from itertools import product

from osu_vision.datasets.library import (
    BEYOND,
    GIMMICK,
    READING,
    TAG,
    entries,
    held_out,
)
from osu_vision.datasets.patterns import Level
from osu_vision.evaluation.exam import Case, slider_cases

# Fast, small and strict: does the hand stay steady?
STEADY = (
    3101174,  # EXILE: jumps and speed, hardly a slider.
    5996447,  # Ojamajo de BANBAN!: pairs of notes 20 ms apart.
    6042898,  # FULL MOON
    6017875,  # breakthrough: streams.
    6042883,  # Reiwai Terrorism: a third are sliders.
    6042703,  # Battle - a3: small circles.
)
# Slow and many at once: does it know which one is next? Stars do not tell,
# so these were chosen by how many notes EZHT shows at the same time.
CROWDED = (
    3101174,  # EXILE: 16 on average.
    6017875,  # breakthrough: 15.
    5209081,  # Hellride
    5949199,  # Kamiari Algorithm
    6005168,  # ChallengeR
    5996447,  # Ojamajo de BANBAN!
)
# Chosen by how many sliders touch themselves, turn back, are very fast or
# lie on the field together.
NASTY_SLIDERS = (
    6042724,  # Psychoboost: 94 touch themselves, 98 turn back.
    6005223,  # Aleph-0
    1813910,  # The Big Black
    1606114,  # Ikusauta Orglry: 12 sliders at once.
    5949207,  # Artificial Petals
    6005187,  # M.E.C.O.
)
STEADY_MODS = "HRDT", "HDHRDT"
READING_MODS = "EZHT", "EZHDHT"
BEYOND_MODS = "", "HD", "HR", "DT", "HDHRDT"
# The same songs with one value changed. Two are crowded, two have nasty
# sliders.
VALUED = 6017875, 6005168, 6005223, 1606114
# From AR 0 with HT, where notes stay for 2400 ms, to AR 10 with DT.
APPROACH_RATES = -5.0, 0.0, 3.0, 5.0, 7.0, 9.0, 11.0
# Large circles hide each other, small ones are hard to hit.
CIRCLE_SIZES = 0.0, 2.0, 4.0, 6.0, 8.0, 10.0
PAIR_GAPS_MS = 45, 30, 20, 15, 10
# Up to 28 and up to 85 sliders at once, where most songs have one at most.
# Players up to v10 practised two easier difficulties of the first song.
OVERLAPPING = 4679228, 2571051


@dataclass(frozen=True)
class Group:
    name: str
    cases: tuple[Case, ...]


def _song(number: int, mods: str) -> Case:
    name = f"{held_out(number).name[:40]} {mods}".rstrip()
    return Case(name, f"#{number}", mods=mods, whole=True)


def _songs(numbers: Iterable[int], mods: Iterable[str]) -> tuple[Case, ...]:
    return tuple(_song(n, m) for m, n in product(mods, numbers))


def _valued(what: str, value: float, mods: Iterable[str]) -> Group:
    """The same songs with this approach rate or circle size."""
    short = {"approach_rate": "AR", "circle_size": "CS"}[what]
    asked = f"{short}{value:g}"
    return Group(
        asked,
        tuple(
            replace(
                case, name=f"{case.name} {asked}", own_values=((what, value),)
            )
            for case in _songs(VALUED, mods)
        ),
    )


def _with_light(mods: Iterable[str]) -> list[str]:
    return [f"{asked}FL" for asked in mods]


def _pairs() -> tuple[Case, ...]:
    return tuple(
        Case(
            f"pairs {gap} ms {turn} {mods}".rstrip(),
            "pair",
            mods=mods,
            level=Level(
                (15_000 / gap, 15_000 / gap), (60, 250), (0, 0), (90, 200)
            ),
            turn=turn,
        )
        for gap in PAIR_GAPS_MS
        for mods in ("", "HD")
        for turn in (1, 2)
    )


def _overlaps() -> tuple[Case, ...]:
    """Sliders that begin while others run, drawn at random and real ones."""
    drawn = tuple(
        Case(
            f"overlap {'fast' if hard else 'slow'} {turn} {mods}".rstrip(),
            "overlap",
            hard,
            mods=mods,
            turn=turn,
        )
        for hard, mods, turn in product((True, False), ("", "HD"), (1, 2, 3))
    )
    return (*drawn, *_songs(OVERLAPPING, ("", "HD")))


def groups() -> tuple[Group, ...]:
    """Everything that is asked, in the order of the report."""
    return (
        Group("steady", _songs(STEADY, STEADY_MODS)),
        Group("crowded", _songs(CROWDED, READING_MODS)),
        Group("nasty sliders", _songs(NASTY_SLIDERS, READING_MODS)),
        *(
            _valued("approach_rate", rate, ("", "HD"))
            for rate in APPROACH_RATES
        ),
        *(_valued("circle_size", size, ("",)) for size in CIRCLE_SIZES),
        Group(
            "beyond 10 stars",
            _songs([entry.map for entry in entries(BEYOND)], BEYOND_MODS),
        ),
        Group(
            "gimmicks",
            _songs([entry.map for entry in entries(GIMMICK)], ("", "HD")),
        ),
        *(
            Group(part, _songs([e.map for e in entries(part)], ("", "HD")))
            for part in (TAG, READING)
        ),
        Group("pairs", _pairs()),
        Group("mazes", tuple(c for c in slider_cases() if c.source == "maze")),
        Group("overlaps", _overlaps()),
        Group("steady FL", _songs(STEADY, _with_light(STEADY_MODS))),
        Group("crowded FL", _songs(CROWDED, _with_light(READING_MODS))),
        Group(
            "nasty sliders FL",
            _songs(NASTY_SLIDERS, _with_light(READING_MODS)),
        ),
    )


def benchmark_cases() -> tuple[Case, ...]:
    """Every game once, although two groups may ask for the same one."""
    return tuple(dict.fromkeys(c for group in groups() for c in group.cases))


def _full_combo(result: dict) -> bool:
    """Nothing broke the combo. A lost end of a slider does not."""
    broken = result["miss"] + result["checks_missed"]
    return not broken and result["failed_ms"] is None


def summary(results: Iterable[dict]) -> list[dict]:
    """What counts, for each group: accuracy alone is full too early."""
    by_name = {result["case"]: result for result in results}
    report = []
    for group in groups():
        played = [by_name[case.name] for case in group.cases]
        total = {
            what: sum(result[what] for result in played)
            for what in ("notes", "miss", "checks", "checks_missed")
        }
        report.append(
            {
                "group": group.name,
                "games": len(played),
                "full_combos": sum(map(_full_combo, played)),
                "survived": sum(r["failed_ms"] is None for r in played),
                "missed_per_1000": 1000 * total["miss"] / total["notes"],
                "mean_accuracy": sum(r["accuracy"] for r in played)
                / len(played),
                **total,
            }
        )
    return report
