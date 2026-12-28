import numpy as np
import pytest

from osu_vision.datasets.beatmap import SLIDER, parse_chart, slider_path

CHART = """osu file format v14
[General]
Mode: 0
[Difficulty]
CircleSize:4
OverallDifficulty:8
ApproachRate:9
SliderMultiplier:1
[TimingPoints]
0,500,4,2,0,60,1,0
1000,-50,4,2,0,60,0,0
[HitObjects]
100,100,500,5,0
100,100,1000,2,0,L|300:100,2,200
256,192,3000,12,0,4000
"""


def test_slider_duration_uses_velocity_and_repeats():
    chart = parse_chart(CHART)
    slider = chart.objects[1]
    assert slider.kind == SLIDER
    # 200 px at 100 px/beat, doubled velocity, 500 ms beats, two passes.
    assert slider.end_ms - slider.start_ms == pytest.approx(1000)
    assert slider.position_at(1500) == pytest.approx([300, 100], abs=1)
    assert slider.position_at(2000) == pytest.approx([100, 100], abs=1)
    assert chart.preempt_ms == pytest.approx(600)


def test_other_modes_are_rejected():
    assert parse_chart(CHART.replace("Mode: 0", "Mode: 1")) is None


@pytest.mark.parametrize(
    "curve", ["L|150:0", "P|50:50|100:0", "B|50:80|100:0|100:0|150:0"]
)
def test_paths_are_evenly_spaced_and_have_requested_length(curve):
    path = slider_path(curve, np.array([0.0, 0.0]), 120)
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    assert path[0] == pytest.approx([0, 0], abs=1e-3)
    assert steps.sum() == pytest.approx(120, rel=0.02)
    assert steps.max() < steps.mean() * 1.2


def test_a_spinner_that_ends_before_it_begins_lasts_no_time():
    text = CHART + "256,192,5000,12,0,4999\n"
    chart = parse_chart(text)
    assert chart.objects[-1].start_ms == chart.objects[-1].end_ms == 5000


@pytest.mark.parametrize(
    ("version", "rate", "dots"),
    [
        # A beat is 500 ms, a slide too, and none is left at the very end.
        (14, 1, []),
        (14, 2, [1250, 1750]),
        (14, 4, [1125, 1250, 1375, 1625, 1750, 1875]),
        # Up to format 7, twice the slider speed meant twice the dots.
        (7, 1, [1250, 1750]),
    ],
)
def test_sliders_have_dots_like_the_game(version, rate, dots):
    text = CHART.replace("format v14", f"format v{version}")
    text = text.replace(
        "[TimingPoints]", f"SliderTickRate:{rate}\n[TimingPoints]"
    )
    slider = parse_chart(text).objects[1]
    assert slider.dots_ms == pytest.approx(dots)
    assert slider.checks_ms == pytest.approx(sorted([*dots, 1500]))


def test_hp_is_read_from_the_chart():
    text = CHART.replace("CircleSize:4", "CircleSize:4\nHPDrainRate:1.5")
    assert parse_chart(text).drain_rate == 1.5


def slider_with(timing, length=200):
    """The slider at 1000 ms, of one slide, with four dots for each beat."""
    text = CHART.replace("1000,-50,4,2,0,60,0,0", timing)
    text = text.replace("[TimingPoints]", "SliderTickRate:4\n[TimingPoints]")
    text = text.replace("L|300:100,2,200", f"L|300:100,1,{length}")
    return [o for o in parse_chart(text).objects if o.kind == SLIDER]


@pytest.mark.parametrize(
    ("timing", "lasts_ms", "dots"),
    [
        ("1000,-100,4,2,0,60,0,0", 1000, 7),
        # Not a number: at the usual speed, but without any dots.
        ("1000,NaN,4,2,0,60,0,0", 1000, 0),
        # The game holds a beat to at least 6 ms.
        ("1000,0.01,4,2,0,60,1,0", 12, 1),
        # One that begins a millisecond later is too late for this slider.
        ("1001,-50,4,2,0,60,0,0", 1000, 7),
        # Of two at one time the one without a beat counts, in any order.
        ("1000,-50,4,2,0,60,0,0\n1000,500,4,2,0,60,1,0", 500, 3),
    ],
)
def test_unusual_timing_counts_as_in_the_game(timing, lasts_ms, dots):
    (slider,) = slider_with(timing)
    assert slider.end_ms - slider.start_ms == pytest.approx(lasts_ms)
    assert len(slider.dots_ms) == dots


def test_a_slider_too_long_for_the_game_is_left_out():
    assert slider_with("1000,-100,4,2,0,60,0,0", length=131_073) == []
