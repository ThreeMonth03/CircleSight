import numpy as np
import pytest

from osu_vision.training.route import AT_A_CHECK, BETWEEN, easy_way

RADIUS, FASTEST_PX = 18.0, 12.0


def length_of(way):
    return np.abs(np.diff(way)).sum()


def a_ball(corners, step_px):
    """One that runs from corner to corner, at the same speed all the way."""
    corners = np.array(corners, complex)
    passed = np.append(0.0, np.cumsum(np.abs(np.diff(corners))))
    at = np.linspace(0, passed[-1], round(passed[-1] / step_px) + 1)
    across, down = (
        np.interp(at, passed, part) for part in (corners.real, corners.imag)
    )
    return across + 1j * down


def test_it_cuts_corners_but_never_loses_the_ball():
    ball = a_ball([0, 40, 40 + 40j, 80 + 40j, 80, 120], 4.0)
    checks = [len(ball) // 2]
    way = easy_way(ball, checks, RADIUS, FASTEST_PX)
    apart = np.abs(way - ball)
    assert apart.max() <= BETWEEN * RADIUS + 1e-6
    assert apart[checks].max() <= AT_A_CHECK * RADIUS + 1e-6
    assert length_of(way) < 0.7 * length_of(ball)


def test_it_lets_go_of_a_ball_that_is_too_fast_and_meets_it_at_the_dot():
    ball = a_ball([0, 200, 200 + 100j, 100j, 20 + 60j], 40.0)
    checks = [len(ball) // 2]
    way = easy_way(ball, checks, RADIUS, FASTEST_PX)
    met = np.abs(way - ball)[[0, *checks, -1]]
    assert met.max() <= AT_A_CHECK * RADIUS + 1e-6
    assert np.abs(way - ball).max() > 2.4 * RADIUS
    from_dot_to_dot = length_of(ball[[0, *checks, -1]])
    assert length_of(way) < 1.05 * from_dot_to_dot < 0.8 * length_of(ball)


def test_it_stays_close_to_a_slow_ball():
    """v10 and v11 were taught to cut the corners of every slider."""
    corners = [0, 60, 60 + 60j, 120 + 60j]
    slow = a_ball(corners, 1.0)
    way = easy_way(slow, [], RADIUS, FASTEST_PX)
    assert np.abs(way - slow).max() <= AT_A_CHECK * RADIUS + 1e-6
    fast = a_ball(corners, 4.0)
    way = easy_way(fast, [], RADIUS, FASTEST_PX)
    assert np.abs(way - fast).max() > 2 * AT_A_CHECK * RADIUS


@pytest.mark.parametrize("steps", [1, 2, 3])
def test_the_shortest_sliders_have_a_way_too(steps):
    ball = np.linspace(0, 30, steps).astype(complex)
    assert len(easy_way(ball, [], RADIUS, FASTEST_PX)) == steps
