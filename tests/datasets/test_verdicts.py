import numpy as np
import pytest

from osu_vision.datasets import effects, verdicts
from osu_vision.datasets.beatmap import SLIDER, HitObject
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


def test_dots_wait_to_be_collected():
    path = np.linspace((0.0, 0.0), (200.0, 0.0), 51)
    slider = HitObject(
        SLIDER, 0, 0, 0.0, 1200.0, path=path, slides=2, dots_ms=(250, 500, 700)
    )
    assert len(effects.ticks(slider, -50.0)) == 2
    assert len(effects.ticks(slider, 300.0)) == 1
    # Those of the way back only show once the ball turned.
    assert effects.ticks(slider, 550.0) == []
    assert len(effects.ticks(slider, 650.0)) == 1
