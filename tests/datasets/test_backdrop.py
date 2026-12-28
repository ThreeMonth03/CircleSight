import numpy as np

from osu_vision.datasets.backdrop import BRIGHTEST, sample_backdrop
from osu_vision.frame import HEIGHT, WIDTH


def test_some_backgrounds_are_black_and_some_are_detailed_pictures():
    images = [sample_backdrop(np.random.default_rng(i)) for i in range(120)]
    assert all(image.shape == (HEIGHT, WIDTH, 3) for image in images)
    black = np.mean([not image.any() for image in images])
    assert 0.3 < black < 0.6
    steps = [np.abs(np.diff(i.astype(int), axis=1)).max() for i in images]
    assert np.mean(np.array(steps) > 15) > 0.15  # Sharp edges.
    assert max(image.max() for image in images) <= 255 * BRIGHTEST


def test_the_same_draw_gives_the_same_background():
    first, second = (sample_backdrop(np.random.default_rng(7)) for _ in "ab")
    assert (first == second).all()
