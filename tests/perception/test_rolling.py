import numpy as np
import pytest

from osu_vision.perception.reading import Detection, Way
from osu_vision.perception.rolling import Rollings


def a_ball(start, end, begin_ms, end_ms, now_ms, whole=True):
    """One that rolls along a straight line."""
    share = np.clip((now_ms - begin_ms) / (end_ms - begin_ms), 0, 1)
    spot = start + (end - start) * share
    way = Way(((end - spot) / 2, end - spot), 0.0, whole)
    return Detection(spot.real, spot.imag, 0.9, way=way)


def test_it_tells_the_end_of_every_ball_by_itself():
    rollings = Rollings()
    for now in range(0, 160, 16):
        # In another order each time, and crossing each other.
        balls = [
            a_ball(50 + 50j, 200 + 50j, 0, 600, now),
            a_ball(60 + 40j, 60 + 160j, 0, 300, now),
        ]
        left = rollings.look(now, balls[:: 1 if now % 32 else -1])
    assert sorted(left) == pytest.approx([300 - now, 600 - now], abs=2)


def test_it_tells_nothing_before_it_knows():
    rollings = Rollings()
    ball = a_ball(50 + 50j, 200 + 50j, 0, 600, 0)
    assert rollings.look(0, [ball]) == [None]
    for now in range(16, 160, 16):
        ball = a_ball(50 + 50j, 200 + 50j, 0, 600, now, whole=False)
        assert rollings.look(now, [ball]) == [None]


def test_after_a_turn_it_measures_again():
    rollings = Rollings()
    for now in range(0, 480, 16):
        if now < 300:
            ball = a_ball(50 + 50j, 200 + 50j, 0, 300, now)
        else:
            ball = a_ball(200 + 50j, 50 + 50j, 300, 600, now)
        (left,) = rollings.look(now, [ball])
        if left is not None:
            assert left == pytest.approx((300 if now < 300 else 600) - now, 2)
    assert left == pytest.approx(600 - now, abs=3)


def test_a_ball_that_was_gone_for_a_moment_is_still_known():
    rollings = Rollings()
    for now in (0, 16, 32, 48, 64, 128):
        ball = a_ball(50 + 50j, 200 + 50j, 0, 600, now)
        (left,) = rollings.look(now, [ball])
    assert left == pytest.approx(600 - 128, abs=2)
