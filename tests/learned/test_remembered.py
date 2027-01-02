import pytest

from osu_vision.learned import notes
from osu_vision.learned.journal import Pressed
from osu_vision.learned.notes import note_table
from osu_vision.learned.remembered import Coming, Remembered
from osu_vision.perception.reading import Detection, Way

STAY_MS = 1200.0
FADED = 0.35  # HD shows no note whose approach is below that.


def watch(memory, dues_ms, until_ms, hidden=True, shown=lambda _now: True):
    """Notes on one spot, looked at every 15 ms for as long as they show."""
    for now in range(0, until_ms, 15):
        heads = [
            Detection(100.0, 80.0, 0.9, approach, hidden=hidden)
            for approach in ((due - now) / STAY_MS for due in dues_ms)
            if (FADED if hidden else 0) < approach < 1 and shown(now)
        ]
        memory.look(float(now), heads, STAY_MS)


def told(memory, now_ms):
    """When the notes out of sight are due."""
    gone = memory.gone(float(now_ms), STAY_MS)
    return sorted(now_ms + note.head.approach * STAY_MS for note in gone)


def test_a_faded_note_is_told_until_it_is_due():
    memory = Remembered()
    watch(memory, [1000], until_ms=990)
    assert told(memory, 990) == pytest.approx([1000], abs=1)
    assert memory.gone(990.0, STAY_MS)[0].ago_ms > 300
    watch(memory, [], until_ms=1200)
    assert not told(memory, 1200)


def test_only_sliders_that_were_never_seen_are_told_from_their_bodies():
    """Of the others the head and the time are known better than that."""
    memory = Remembered()
    watch(memory, [1000], until_ms=800)

    def end(x, to, due_ms):
        way = Way((complex(to - x),), 0.0, True)
        left = (due_ms - 800) / STAY_MS
        return Detection(x, 80.0, 0.3, left, True, hidden=True, way=way)

    ends = [end(102.0, 140.0, 1040), end(140.0, 102.0, 960)]
    others = [end(100.0, 140.0, 1180), end(180.0, 220.0, 1000)]
    assert memory.missed(800.0, [*ends, *others], STAY_MS) == others
    assert not memory.missed(800.0, others, None)


def test_a_press_takes_the_earliest_note_under_the_cursor():
    memory = Remembered()
    watch(memory, [1000, 1060, 1120], until_ms=990)
    assert told(memory, 990) == pytest.approx([1000, 1060, 1120], abs=1)
    beside = Pressed(998, 160 + 80j)
    memory.press([beside], radius=18.0)
    assert len(told(memory, 990)) == 3
    memory.press([beside, Pressed(1001, 104 + 82j)], radius=18.0)
    assert told(memory, 990) == pytest.approx([1060, 1120], abs=1)


def test_what_should_be_seen_but_is_not_is_soon_forgotten():
    """Neither HD nor the dark explains why it has gone."""
    memory = Remembered()
    watch(memory, [1000], 700, hidden=False, shown=lambda now: now < 500)
    assert not told(memory, 700)


def test_with_flashlight_notes_stay_when_the_light_leaves():
    memory = Remembered(flashlight=True)
    watch(memory, [1000], 960, hidden=False, shown=lambda now: now < 200)
    assert told(memory, 960) == pytest.approx([1000], abs=1)


def test_the_table_tells_how_long_a_note_has_been_out_of_sight():
    memory = Remembered()
    watch(memory, [1000], until_ms=900)
    seen = Detection(50.0, 60.0, 0.9, approach=0.6)
    gone = memory.gone(900.0, STAY_MS)
    table = note_table([Coming(seen), *gone], [], STAY_MS)
    assert table[0, notes.LEFT] == pytest.approx(0.1, abs=0.002)
    assert table[0, notes.AGO] > 0.25
    assert table[1, notes.AGO] == 0
    assert table[1, notes.LEFT] == pytest.approx(0.72)
