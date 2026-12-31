import numpy as np
import pytest

from osu_vision.control.motion import MotionLimits
from osu_vision.learned.answer import (
    BIN_MS,
    BINS,
    CLEAR_MS,
    KNOTS,
    NOTED,
    PATH_UNIT_PX,
    Answer,
    carry_out,
)
from osu_vision.learned.journal import Journal

CAPTURED_MS, BEGIN_MS = 1000.0, 1020


def answer(presses=(), held=False, aside_px=0.0):
    """Presses are in ms after the picture."""
    press = np.zeros((NOTED, BINS))
    press[:, -1] = 20
    for row, at_ms in enumerate(presses):
        press[row, -1] = 0
        press[row, round(at_ms / BIN_MS)] = 20
    path = np.zeros((KNOTS, 2))
    path[:, 0] = aside_px / PATH_UNIT_PX * np.arange(1, KNOTS + 1) / KNOTS
    return Answer(path, press, np.full(KNOTS, 9.0 if held else -9.0))


def told(answer):
    journal = Journal()
    journal.settle(BEGIN_MS)
    return carry_out(answer, CAPTURED_MS, BEGIN_MS, journal)


def pressed_at(commands):
    """Ms after the picture at which the number of presses goes up."""
    counts = np.array([0, *(command.press for command in commands)])
    ticks = np.nonzero(np.diff(counts))[0]
    return list(ticks + BEGIN_MS - CAPTURED_MS)


def test_it_presses_when_the_player_says():
    assert pressed_at(told(answer([40, 72]))) == pytest.approx([40, 72], abs=1)


def test_one_plan_holds_every_press_of_the_fastest_stream():
    presses = [22, 37, 52, 67, 82]
    assert pressed_at(told(answer(presses))) == pytest.approx(
        [p for p in presses if p < BEGIN_MS - CAPTURED_MS + 64], abs=1
    )


def test_a_press_that_is_already_late_comes_at_once():
    assert pressed_at(told(answer([6]))) == [20]


def test_nothing_is_pressed_when_the_player_says_not_that_soon():
    commands = told(answer())
    assert not any(command.pressed for command in commands)


def test_a_key_that_is_wanted_early_waits_for_its_press():
    """Going down before would hit the note at the wrong time."""
    commands = told(answer([70], held=True))
    due = 70 - (BEGIN_MS - CAPTURED_MS)
    before = commands[round(due - CLEAR_MS) + 1 : round(due) - 1]
    assert before
    assert not any(command.pressed for command in before)
    assert commands[round(due) + 1].pressed


def test_the_cursor_follows_the_way_within_the_limits_of_a_hand():
    commands = told(answer(aside_px=2000))
    x = np.array([command.x for command in commands])
    speed = np.diff(x)
    assert x[-1] > x[0] + 50
    assert speed.max() <= MotionLimits.speed_px_ms + 1e-6
    assert np.diff(speed).max() <= MotionLimits.acceleration_px_ms2 + 1e-6


@pytest.mark.parametrize("across_px", [150, 230])
def test_a_smooth_jump_across_the_playfield_in_64_ms_stops_there(across_px):
    """As in EXILE [ERROR] with HR and DT. Tight limits shoot far past."""
    share = np.arange(1, KNOTS + 1) / KNOTS
    path = np.zeros((KNOTS, 2))
    path[:, 0] = share**3 * (10 - 15 * share + 6 * share**2)
    path *= across_px / PATH_UNIT_PX
    still = answer()
    x = [command.x for command in told(Answer(path, still.press, still.keys))]
    assert x[-1] - x[0] == pytest.approx(across_px, abs=5)
    assert max(x) - x[0] < across_px + 5


def test_a_key_stays_down_until_the_next_press_whatever_is_asked_for():
    """A turn of a slider looks a little like its end."""
    commands = told(answer([30], held=False))
    first = round(30 - (BEGIN_MS - CAPTURED_MS)) + 1
    assert all(command.pressed for command in commands[first:])
