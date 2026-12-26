"""Many games may ask one graphics card, and each gets its own answers."""

import numpy as np
import pytest
import torch

from osu_vision.evaluation.shared_eyes import MOST_SPOTS, SharedEyes, take_seat
from osu_vision.frame import HEIGHT, WIDTH
from osu_vision.perception.detector import ObjectDetector, Shape, save_detector
from osu_vision.perception.ring_network import (
    RingNetwork,
    load_eyes,
    save_rings,
)
from osu_vision.perception.rings import ANGLES, RADII
from osu_vision.workers import worker_pool

ALONE_PX = 1e-4  # Batches round differently.
_eyes = None


def _sit_down(invitation):
    global _eyes
    _eyes = take_seat(invitation)


def _questions(seed):
    rng = np.random.default_rng(seed)
    picture = rng.integers(0, 256, (HEIGHT, WIDTH, 9), np.uint8)
    count = MOST_SPOTS + 3 if seed == 1 else 2  # More than fit at once.
    return picture, rng.integers(0, 256, (count, ANGLES, RADII, 9), np.uint8)


def _ask(seed):
    picture, spots = _questions(seed)
    return _eyes.network(picture), _eyes.rings(spots)


@pytest.fixture
def networks(tmp_path):
    torch.manual_seed(3)
    save_detector(tmp_path / "a.pt", ObjectDetector(Shape(widths=(8, 8, 8))))
    save_rings(tmp_path / "b.pt", RingNetwork())
    return tmp_path / "a.pt", tmp_path / "b.pt"


def test_every_game_gets_its_own_answers(networks):
    alone = load_eyes(*networks, "cpu")
    with (
        SharedEyes(*networks, "cpu", 3) as shared,
        worker_pool(3, _sit_down, shared.invitation) as pool,
    ):
        answers = list(pool.map(_ask, range(6)))
    for seed, (maps, lines) in enumerate(answers):
        picture, spots = _questions(seed)
        assert maps == pytest.approx(alone.network(picture), abs=ALONE_PX)
        assert lines == pytest.approx(alone.rings(spots), abs=ALONE_PX)
