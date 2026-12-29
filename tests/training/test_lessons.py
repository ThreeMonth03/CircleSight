from collections import Counter

import numpy as np
import pytest

from osu_vision.datasets.beatmap import CIRCLE, Chart, HitObject
from osu_vision.datasets.mods import split_mods, with_mods
from osu_vision.training.lessons import (
    HARSHEST,
    HIGHEST_RATE,
    MOST_AT_ONCE,
    SHORTEST_GAP_MS,
    SLOWEST_PREEMPT_MS,
    TOP_SPEED,
    draw_mods,
    hurried,
    rush,
    with_own_values,
)


def a_chart(gap_ms, notes=60):
    return Chart(
        "test",
        *(4.0, 9.0, 8.0),
        [
            HitObject(CIRCLE, 100, 100, gap_ms * n, gap_ms * n)
            for n in range(notes)
        ],
    )


def test_every_combination_of_mods_is_practised_and_none_most_of_the_time():
    rng = np.random.default_rng(0)
    drawn = Counter(draw_mods(rng) for _ in range(20_000))
    assert len(drawn) == 2 * 3 * 3 * 2  # HD, size, speed, FL.
    assert min(drawn.values()) > 20
    hidden = sum(n for mods, n in drawn.items() if "HD" in split_mods(mods))
    assert 0.45 < hidden / 20_000 < 0.55


def test_calm_charts_are_not_made_faster():
    rng = np.random.default_rng(0)
    drawn = {draw_mods(rng, calm=True) for _ in range(2_000)}
    assert not any("DT" in split_mods(mods) for mods in drawn)
    assert any("HT" in split_mods(mods) for mods in drawn)


@pytest.mark.parametrize("mods", ["", "DT", "HT"])
def test_own_values_reach_the_ends_of_the_scales(mods):
    rng = np.random.default_rng(0)
    chart = with_mods(a_chart(gap_ms=300), mods)
    made = [with_own_values(chart, rng) for _ in range(500)]
    rates = [one.approach_rate for one in made]
    assert min(rates) < 1 and 10.5 < max(rates) <= HIGHEST_RATE
    windows = [one.great_window_ms / one.clock_rate for one in made]
    assert min(windows) == pytest.approx(80 - 6 * HARSHEST, abs=1)
    assert min(one.circle_size for one in made) < 2.5
    assert max(one.circle_size for one in made) > 8


def test_own_values_do_not_fill_the_screen_with_a_stream():
    rng = np.random.default_rng(0)
    for _ in range(200):
        chart = with_own_values(a_chart(gap_ms=60), rng)
        assert chart.preempt_ms <= 60 * MOST_AT_ONCE + 1


def test_a_chart_of_few_notes_gets_its_own_values_too():
    chart = with_own_values(a_chart(300, notes=4), np.random.default_rng(0))
    assert SLOWEST_PREEMPT_MS >= chart.preempt_ms > 200


@pytest.mark.parametrize("mods", ["", "DT"])
def test_hurried_charts_stay_within_what_can_be_played(mods):
    rng = np.random.default_rng(0)
    chart = with_mods(a_chart(gap_ms=90), mods)
    made = [hurried(chart, rng) for _ in range(300)]
    gaps = [np.diff([o.start_ms for o in one.objects]).min() for one in made]
    assert min(gaps) >= SHORTEST_GAP_MS - 0.1
    assert max(one.clock_rate for one in made) <= TOP_SPEED + 1e-6
    assert max(gaps) - min(gaps) > 5


def test_a_chart_at_the_limit_is_not_hurried():
    chart = a_chart(gap_ms=40)
    assert hurried(chart, np.random.default_rng(0)) is chart


def test_a_rush_reaches_the_speed_that_nobody_has_mapped():
    rng = np.random.default_rng(0)
    made = [rush(rng) for _ in range(200)]
    gaps = [np.diff([o.start_ms for o in one.objects]).min() for one in made]
    assert 10 - 0.1 < min(gaps) < 12
    assert max(gaps) > 40
