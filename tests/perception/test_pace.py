import numpy as np
import pytest

from osu_vision.perception.pace import Pace
from osu_vision.perception.reading import Detection


def watch(pace, stay_ms, notes, start_ms=0.0, hidden=False, noise=0.004):
    """Lone notes, one after the other, each on a spot of its own."""
    rng = np.random.default_rng(2)
    for number in range(notes):
        x = 30.0 + 40 * (number % 6)
        for age in np.arange(0, stay_ms, 16.0):
            approach = 1 - age / stay_ms + rng.normal(0, noise)
            now = start_ms + number * (stay_ms + 100) + age
            pace.add(now, [Detection(x, 80, 1.0, approach, hidden=hidden)])
    return start_ms + notes * (stay_ms + 100)


@pytest.mark.parametrize("hidden", [False, True])
@pytest.mark.parametrize("stay_ms", [300.0, 600.0, 1800.0])
def test_one_note_tells_how_long_all_of_them_stay(stay_ms, hidden):
    pace = Pace()
    assert pace.ms is None
    watch(pace, stay_ms, 2, hidden=hidden)
    assert pace.ms == pytest.approx(stay_ms, rel=0.05)


def test_the_ring_of_the_first_note_counts_more_than_all_that_fade():
    """Fading notes of slow maps read as if they stayed 10 % longer."""
    pace = Pace()
    then = watch(pace, 2400.0, 1)
    then = watch(pace, 2640.0, 20, then, hidden=True)
    assert pace.ms == pytest.approx(2400.0, rel=0.02)
    then = watch(pace, 600.0, 1, then)
    watch(pace, 630.0, 6, then, hidden=True)
    assert pace.ms == pytest.approx(600.0, rel=0.06)


def test_notes_that_fade_too_fast_are_not_another_map():
    """In a real FREEDOM DiVE with HDHRDT they seemed to stay 16 % shorter."""
    pace = Pace()
    then = watch(pace, 309.0, 1)
    watch(pace, 260.0, 40, then, hidden=True)
    assert pace.ms == pytest.approx(309.0, rel=0.02)


def test_a_ring_amid_notes_that_fade_is_a_misreading():
    """In a real Nhelv with HDHR one note passed for having its ring."""
    pace = Pace()
    then = watch(pace, 450.0, 1)
    then = watch(pace, 420.0, 20, then, hidden=True)
    then = watch(pace, 395.0, 1, then)
    assert pace.ms == pytest.approx(450.0, rel=0.02)
    # The first ring of the next map, after a while in the menu.
    watch(pace, 500.0, 1, then + 5000)
    watch(pace, 480.0, 20, then + 6000, hidden=True)
    assert pace.ms == pytest.approx(500.0, rel=0.02)


def test_notes_that_hide_each_other_do_not_count():
    pace = Pace()
    for now in np.arange(0, 2000, 16.0):
        # Always one that has come up and one that goes: together they stand.
        pace.add(now, [Detection(60, 60, 1.0, 0.6, hidden=True)])
        pace.add(now, [Detection(9, 9, 1.0, 0.5), Detection(11, 9, 1.0, 0.7)])
    assert pace.ms is None


def test_another_map_is_noticed_after_a_few_notes():
    pace = Pace()
    then = watch(pace, 600.0, 16)
    watch(pace, 300.0, 6, then)
    assert pace.ms == pytest.approx(300.0, rel=0.05)


def test_shapes_in_a_background_teach_nothing():
    """During a break in Nhelv a chessboard passed for slow notes."""
    pace = Pace()
    then = watch(pace, 500.0, 16)
    for age in np.arange(0, 9000, 16.0):
        shape = Detection(143, 43, 0.5, 0.7 - 0.4 * (age % 1000) / 1000)
        pace.add(then + age, [shape])
    assert pace.ms == pytest.approx(500.0, rel=0.05)
