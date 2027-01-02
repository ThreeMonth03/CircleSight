"""Stacks with HD at AR 10 with DT, looked at 60 times a second."""

import numpy as np
import pytest

from osu_vision.learned.joined import Joined
from osu_vision.learned.journal import Pressed
from osu_vision.learned.remembered import Remembered
from osu_vision.perception.reading import Detection

STAY_MS = 300.0
FADED, FIRST_SEEN = 0.38, 0.87
DUES_MS = [400, 444, 488]
LOOKS_MS = range(100, 330, 16)


def watch(memory, tells, looks_ms=LOOKS_MS):
    """`tells` says when the notes are due that one picture shows."""
    for number, now in enumerate(looks_ms):
        approaches = ((due - now) / STAY_MS for due in tells(number))
        heads = [
            Detection(100.0, 80.0, 0.9, approach, hidden=True)
            for approach in approaches
            if FADED < approach < FIRST_SEEN
        ]
        memory.look(float(now), heads, STAY_MS)


def dues_told(memory, after_ms=LOOKS_MS[-1]):
    """Of all the notes that are known, once a picture shows none of them."""
    now_ms = after_ms + 1.0
    gone = memory.gone(now_ms, STAY_MS)
    return sorted(now_ms + note.head.approach * STAY_MS for note in gone)


def test_a_note_that_most_pictures_miss_is_told_all_the_same():
    """Where one was skipped, 31 percent of the pictures told of it."""
    memory = Remembered()

    def tells(number):
        return DUES_MS if 6 <= number <= 8 else [DUES_MS[0], DUES_MS[2]]

    watch(memory, tells)
    assert dues_told(memory) == pytest.approx(DUES_MS, abs=2)


def test_a_note_told_twice_by_some_pictures_stays_one():
    memory = Remembered()

    def tells(number):
        return [400, 415] if number % 3 == 0 else [400]

    watch(memory, tells)
    assert dues_told(memory) == pytest.approx([400], abs=5)


def test_what_a_single_picture_tells_is_not_remembered():
    memory = Remembered()
    watch(memory, lambda number: [400, 460] if number == 9 else [400])
    assert dues_told(memory) == pytest.approx([400], abs=2)


def test_every_picture_of_a_note_has_its_vote():
    """Whatever kind of number the time of a stay is."""
    stay_ms, looks_ms = np.float64(STAY_MS + 1 / 3), range(150, 280, 13)
    for due in np.arange(400, 410, 0.7):
        joined = Joined()
        for now in looks_ms:
            left = (due - now) / stay_ms
            head = Detection(100.0, 80.0, 0.9, left, doubt=0.031, hidden=True)
            told, _ = joined.look(float(now), [head], stay_ms)
        [note] = told
        assert note.seen_ms == looks_ms[-1]
        assert note.due_ms == pytest.approx(due, abs=0.1)


def test_a_note_that_was_hit_does_not_come_back():
    memory = Remembered()
    watch(memory, lambda _: DUES_MS)
    memory.press([Pressed(399, 101 + 80j)], radius=18.0)
    watch(memory, lambda _: DUES_MS[1:], range(404, 420, 16))
    assert dues_told(memory, 404) == pytest.approx(DUES_MS[1:], abs=2)


def test_a_note_is_told_with_the_share_of_pictures_that_back_it():
    """A third reads one 30 ms late, and one tells of a note that is not."""
    memory, looks_ms = Remembered(), LOOKS_MS[3:12]
    latest = looks_ms[-1]

    def heads(number, now):
        late = 30 if number % 3 == 0 else 0
        dues = [400 + late, *([460] if now == latest else [])]
        return [
            Detection(100.0, 80.0, 0.9, (due - now) / STAY_MS, hidden=True)
            for due in dues
        ]

    for number, now in enumerate(looks_ms):
        shown = heads(number, now)
        memory.look(float(now), shown, STAY_MS)
    told = memory.seen(float(latest), shown, STAY_MS)
    assert told[0].backing.share > 0.6
    assert told[1].backing.share == 0
    assert memory.gone(latest + 1.0, STAY_MS)[0].backing.share > 0.6
