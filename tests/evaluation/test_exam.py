from collections import Counter
from pathlib import Path

import numpy as np

from osu_vision.datasets.beatmap import CIRCLE, Chart, HitObject
from osu_vision.datasets.library import LADDER, WORLD_CUP, entries
from osu_vision.datasets.mods import split_mods
from osu_vision.evaluation import exam
from osu_vision.evaluation.exam import (
    Case,
    Rig,
    Table,
    mod_cases,
    pile_cases,
    slider_cases,
    stream_cases,
    value_cases,
)


def test_every_exam_is_the_same_for_everyone(tmp_path):
    case, rig = Case("mixed", "mixed"), Rig(tmp_path / "unused.pt")
    first, second = (Table.set_up(case, rig) for _ in range(2))
    assert np.array_equal(first.game.frame(5000), second.game.frame(5000))


def test_the_ladder_has_as_many_games_on_every_step():
    steps = Counter(int(entry.stars) for entry in entries(LADDER))
    assert steps == dict.fromkeys(range(9, 15), 16)
    listed = {entry.map for entry in entries(WORLD_CUP)}
    assert {entry.map for entry in entries(LADDER)} <= listed


def test_the_mods_paper_asks_for_every_possible_combination():
    asked = Counter(frozenset(split_mods(case.mods)) for case in mod_cases())
    assert len(asked) == 2 * 3 * 3 * 2
    assert set(asked.values()) == {3}


def test_the_piles_paper_does_not_shift_stacked_notes():
    real = [case for case in pile_cases() if case.source.startswith("#")]
    assert {dict(case.own_values)["stack_leniency"] for case in real} == {0.0}
    for kind in ("pile", "uneven pile"):
        case = next(case for case in pile_cases() if case.source == kind)
        table = Table.set_up(case, Rig(Path("unused.pt")))
        assert table.game.chart.stack_leniency == 0.0


def test_every_game_of_the_sliders_paper_has_its_own_chart():
    rig = Rig(Path("unused.pt"))
    charts = [
        Table.set_up(case, rig).game.chart
        for case in slider_cases()
        if case.source == "maze" and case.hard and not case.mods
    ]
    starts = {tuple(obj.x for obj in chart.objects) for chart in charts}
    assert len(charts) == len(starts) == 3
    assert all(any(obj.dots_ms for obj in c.objects) for c in charts)


def test_a_real_chart_can_get_other_values(monkeypatch):
    chart = Chart("one", 4.0, 9.0, 8.0, [HitObject(CIRCLE, 1, 1, 0, 0)])
    monkeypatch.setattr(exam, "_notes", lambda *_: chart)
    case = next(
        c for c in value_cases() if dict(c.own_values) == {"approach_rate": 11}
    )
    table = Table.set_up(case, Rig(Path("unused.pt")))
    assert table.game.chart.approach_rate == 11.0
    assert table.game.chart.circle_size == 4.0


def test_the_streams_paper_never_asks_the_same_chart_twice():
    rig = Rig(Path("unused.pt"))
    drawn = [
        Table.set_up(case, rig).game.chart.objects
        for case in stream_cases()
        if "42 ms" in case.name
    ]
    ways = {tuple((o.x, o.y) for o in objects) for objects in drawn}
    # With and without HD the same ones, so that both can be compared.
    assert len(ways) == len(drawn) / 2
