from collections import Counter

import pytest

from osu_vision.evaluation import benchmark, exam
from osu_vision.evaluation.exam import CASES, Rig, Table

PERFECT = {
    "accuracy": 1.0,
    "notes": 500,
    "miss": 0,
    "checks": 10,
    "checks_missed": 0,
    "tails_missed": 0,
    "failed_ms": None,
}


def summed_up(changes=None):
    """The report when every game but some is perfect."""
    results = [
        {"case": case.name, **PERFECT, **(changes or {}).get(case.name, {})}
        for case in benchmark.benchmark_cases()
    ]
    return {group["group"]: group for group in benchmark.summary(results)}


def test_no_two_games_share_a_name():
    # The report finds a game by its name.
    names = Counter(case.name for case in benchmark.benchmark_cases())
    assert set(names.values()) == {1}


def test_flashlight_never_hides_in_another_group():
    for group in benchmark.groups():
        lit = {"FL" in case.mods for case in group.cases}
        assert lit == {group.name.endswith("FL")}


def test_a_lost_dot_breaks_a_full_combo_but_a_lost_end_does_not():
    dot, end = (case.name for case in benchmark.groups()[0].cases[:2])
    steady = summed_up({dot: {"checks_missed": 1}, end: {"tails_missed": 1}})[
        "steady"
    ]
    assert steady["full_combos"] == steady["games"] - 1


def test_a_failed_game_is_no_full_combo():
    name = benchmark.groups()[0].cases[0].name
    steady = summed_up({name: {"failed_ms": 9000.0}})["steady"]
    assert steady["full_combos"] == steady["survived"] == steady["games"] - 1


def test_a_miss_counts_the_same_in_a_short_and_in_a_long_song():
    name = benchmark.groups()[0].cases[0].name
    steady = summed_up({name: {"miss": 60, "notes": 1500}})["steady"]
    notes = 500 * (steady["games"] - 1) + 1500
    assert steady["missed_per_1000"] == pytest.approx(1000 * 60 / notes)


def test_the_slowest_notes_stay_as_long_as_ht_can_make_them():
    slowest = exam.Chart("slow", 4.0, 0.0, 8.0, [])
    slowest = exam.with_mods(slowest, "HT")
    assert slowest.approach_rate == pytest.approx(
        min(benchmark.APPROACH_RATES)
    )


def test_a_benchmark_song_is_played_whole(monkeypatch, tmp_path):
    chart = exam.practice_chart(
        "jump", exam.np.random.default_rng(0), 90, exam.HARD
    )
    monkeypatch.setattr(exam, "read", lambda entry: chart)
    case = benchmark.groups()[0].cases[0]
    table = Table.set_up(case, Rig(tmp_path / "unused.pt", seconds=20))
    assert len(table.game.chart.objects) == len(chart.objects)
    assert case not in CASES
