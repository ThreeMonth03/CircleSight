"""Slider bodies have the size of the game, wherever they lie."""

import numpy as np
import pytest

from osu_vision.datasets import drawing

BLACK, WHITE = (0, 0, 0), (255, 255, 255)
STRAIGHT = np.array([[60.0, 100.0], [200.0, 100.0]])


def painted(line, alpha=1.0, border=(14.0, 12.0), middle=BLACK):
    image = np.zeros((224, 288, 3), np.uint8)
    drawing.tube(image, line, border, WHITE, middle, BLACK, alpha)
    return image[..., 0].astype(float)


@pytest.mark.parametrize("shift", [0.0, 0.3, 0.5])
def test_the_border_of_a_slider_is_as_wide_as_asked(shift):
    column = painted(STRAIGHT + [0, shift])[:, 130] / 255
    rows = np.arange(len(column))
    above = rows < 100
    assert column[above].sum() == pytest.approx(2, abs=0.1)
    middle = (column * rows)[above].sum() / column[above].sum()
    assert 100 + shift - middle == pytest.approx(13, abs=0.1)


def test_the_border_goes_round_the_end():
    image = painted(STRAIGHT)
    assert image[100, 213] == 255  # 13 pixels beyond the last point.
    assert image[100, 205] == 0


def test_a_body_is_lightest_along_its_middle_and_covers_what_it_should():
    image = painted(STRAIGHT, alpha=0.5, middle=(100, 100, 100))
    assert image[100, 130] == pytest.approx(50, abs=1)
    assert image[106, 130] == pytest.approx(25, abs=1)
    assert image[87, 130] == pytest.approx(127, abs=1)


@pytest.mark.parametrize(
    "line",
    [np.full((2, 2), 50.0), STRAIGHT - [400, 0], STRAIGHT + [150, 120]],
    ids=["a point", "beyond the edge", "across a corner"],
)
def test_a_body_may_lie_anywhere(line):
    drawn = painted(line).any()
    assert drawn == bool((line >= 0).all())
