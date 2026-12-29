from dataclasses import replace

import numpy as np
import pytest

from osu_vision.datasets import effects, verdicts
from osu_vision.datasets.beatmap import SLIDER, Chart, HitObject
from osu_vision.datasets.style import lab_style
from osu_vision.frame import HEIGHT, WIDTH

SPOT, RADIUS = (100.0, 90.0), 18.0


def drawn(result: int, elapsed: float) -> np.ndarray:
    image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    verdicts.draw_verdict(image, SPOT, RADIUS, result, elapsed)
    return image


@pytest.mark.parametrize("result", [verdicts.OK, verdicts.MEH, verdicts.MISS])
def test_a_mark_stays_for_a_second_near_the_note(result):
    assert not drawn(result, 0).any()
    assert drawn(result, 300).max() > drawn(result, 900).max() > 0
    assert not drawn(result, verdicts.MARK_MS).any()
    rows, columns = np.nonzero(drawn(result, 300).any(axis=2))
    assert abs(columns.mean() - SPOT[0]) < 3 and abs(rows.mean() - SPOT[1]) < 4
    assert np.ptp(columns) < 2 * RADIUS


def test_only_a_cross_sinks():
    def height(result, elapsed):
        return np.nonzero(drawn(result, elapsed).any(axis=2))[0].mean()

    assert height(verdicts.MISS, 900) > height(verdicts.MISS, 200) + 5
    assert height(verdicts.OK, 900) == pytest.approx(
        height(verdicts.OK, 200), abs=1
    )


def a_style(**more):
    chart = Chart("t", 4, 9, 8, [])  # Notes show 600 ms before they are due.
    return replace(lab_style(np.random.default_rng(0), chart), **more)


def test_dots_fade_in_before_the_ball_gets_there():
    path = np.linspace((0.0, 0.0), (200.0, 0.0), 51)
    slider = HitObject(
        SLIDER, 0, 0, 0.0, 1200.0, path=path, slides=2, dots_ms=(250, 500, 700)
    )

    def seen(now, **more):
        found = effects.ticks(slider, now, a_style(**more))
        return {round(float(spot[0])): alpha for spot, alpha in found}

    assert seen(-300.0) == {}  # The body shows by then.
    assert seen(-200.0) == {84: pytest.approx(71 / 150)}
    assert seen(50.0) == {84: 1.0, 168: 1.0}
    # Those of the way back show shortly before the ball turns.
    assert seen(440.0).keys() == {168}
    assert seen(550.0) == {168: pytest.approx(2 / 3)}
    assert seen(700.0) == {}
    hidden = seen(200.0, hidden=True)
    assert 0 < hidden[84] < 0.2 < hidden[168] < 1


def test_dots_fade_as_much_faster_as_the_song_runs():
    path = np.linspace((0.0, 0.0), (200.0, 0.0), 51)
    slider = HitObject(SLIDER, 0, 0, 0.0, 600.0, path=path, dots_ms=(300,))
    faster = replace(slider, end_ms=400.0, dots_ms=(200,))
    usual, fast = a_style(), a_style(rate=1.5, preempt=400.0)
    for moment in (-240.0, -180.0, -90.0):
        ((_, one),) = effects.ticks(slider, moment, usual)
        ((_, other),) = effects.ticks(faster, moment / 1.5, fast)
        assert one == pytest.approx(other)
