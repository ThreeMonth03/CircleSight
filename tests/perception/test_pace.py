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
    watch(pace, 630.0, 9, then, hidden=True)
    assert pace.ms == pytest.approx(600.0, rel=0.02)


def test_notes_that_fade_too_fast_are_not_another_map():
    """In a real FREEDOM DiVE with HDHRDT they seemed to stay 16 % shorter.

    The ring said 309 ms, and 300 was right. But in absolute, with the same
    mods, rings said 363 and 341, so at this speed neither is trusted alone.
    """
    pace = Pace()
    then = watch(pace, 309.0, 1)
    watch(pace, 260.0, 40, then, hidden=True)
    assert pace.ms == pytest.approx(300.0, rel=0.08)


def test_a_ring_amid_notes_that_fade_is_a_misreading():
    """In a real Nhelv with HDHR one note passed for having its ring."""
    pace = Pace()
    then = watch(pace, 450.0, 1)
    then = watch(pace, 420.0, 20, then, hidden=True)
    then = watch(pace, 395.0, 1, then)
    assert pace.ms == pytest.approx(450.0, rel=0.02)
    # The first ring of the next map, after a while in the menu.
    watch(pace, 500.0, 1, then + 12_000)
    watch(pace, 480.0, 20, then + 13_000, hidden=True)
    assert pace.ms == pytest.approx(500.0, rel=0.02)


def test_the_circle_around_a_ball_teaches_nothing():
    """After a slider it closed like a ring, and EXILE was lost in seconds."""
    pace = Pace()
    then = watch(pace, 300.0, 1)
    pace.add(then, [], [Detection(100, 80, 1.0, 0.0)])
    for age in np.arange(0, 200, 16.0):
        circle = Detection(104, 80, 1.0, 0.5 - age / 700, radius=15.0)
        pace.add(then + age, [circle])
    pace.add(then + 1000, [])
    assert pace.ms == pytest.approx(300.0, rel=0.05)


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


def test_a_burst_of_misread_notes_does_not_move_what_a_song_has_told():
    """In EXILE with HDHR a stream read 20 % too long, now and then.

    The player believed it for some seconds, and pressed 30 ms late.
    """
    pace = Pace()
    then = watch(pace, 450.0, 1)
    then = watch(pace, 440.0, 40, then, hidden=True)
    before = pace.ms
    watch(pace, 540.0, 7, then, hidden=True)
    assert pace.ms == pytest.approx(before, rel=0.02)


def test_crowded_notes_that_fade_wrongly_do_not_undo_the_first_ring():
    """In a real EXILE with EZHDHT, 1600 ms were known for two minutes.

    Then eight crowded notes in a row read too long. The ring was forgotten,
    and both players pressed 60 ms late until the end.
    """
    pace = Pace()
    then = watch(pace, 1600.0, 1)
    then = watch(pace, 1500.0, 20, then, hidden=True)
    watch(pace, 1900.0, 9, then, hidden=True)
    assert pace.ms == pytest.approx(1600.0, rel=0.03)


def test_a_wrong_first_ring_is_dropped_once_notes_have_faded():
    """In EXILE the pictures before the first note held slow rings."""
    pace = Pace()
    then = watch(pace, 460.0, 1)
    then = watch(pace, 1130.0, 2, then)
    watch(pace, 440.0, 6, then, hidden=True)
    assert pace.ms == pytest.approx(450.0, rel=0.04)


def test_a_note_hidden_for_a_moment_tells_most_by_its_longer_part():
    """In ChallengeR with HD at AR 5 the first ring was lost for a while.

    What was seen before read 17 % short. The player believed the middle of
    both parts, and pressed the whole song 30 ms early.
    """
    pace = Pace()
    for age in np.arange(120, 330, 16.0):
        ring = Detection(27, 48, 1.0, 0.99 - age / 1000)
        pace.add(age, [ring])
    pace.add(400, [])
    for age in np.arange(650, 1200, 16.0):
        ring = Detection(27, 48, 1.0, 1 - age / 1200)
        pace.add(age, [ring])
    watch(pace, 1160.0, 20, 1200.0, hidden=True)
    assert pace.ms == pytest.approx(1200.0, rel=0.02)


def test_a_note_that_seems_to_fade_does_not_outweigh_many_rings():
    """In Artificial Petals with EZHTFL one read as if it stayed 255 ms.

    It was at the edge of the light. Every note after it came too early.
    """
    pace = Pace()
    then = watch(pace, 1630.0, 16)
    then = watch(pace, 255.0, 1, then, hidden=True)
    assert pace.ms == pytest.approx(1630.0, rel=0.02)
    watch(pace, 1630.0, 3, then)
    assert pace.ms == pytest.approx(1630.0, rel=0.02)


def test_a_map_that_begins_with_a_stream_tells_by_its_first_ring():
    """With Hidden only that one has a ring, and no note lies alone."""
    pace, stay_ms = Pace(), 555.0
    for now in np.arange(0, 0.5 * stay_ms, 22):
        first = Detection(145, 138, 0.9, 1 - now / stay_ms, radius=22)
        beside = Detection(149, 131, 0.9, 0.7, hidden=True, radius=22)
        pace.add(now, [first, beside] if now > 100 else [first])
    assert pace.ms == pytest.approx(stay_ms, rel=0.03)


def test_a_first_look_that_reads_too_early_does_not_spoil_the_ring():
    """These are the looks of a real play, which pressed 17 ms early."""
    looks = {0: 0.85, 14: 0.89, 24: 0.86, 46: 0.8, 61: 0.74, 81: 0.68}
    looks |= {97: 0.61, 116: 0.55, 122: 0.54, 139: 0.48, 152: 0.44}
    looks |= {170: 0.38}
    pace = Pace()
    for now, approach in looks.items():
        pace.add(now, [Detection(151, 188, 0.77, approach, radius=17)])
    pace.add(300.0, [])
    assert pace.ms == pytest.approx(300, rel=0.03)
