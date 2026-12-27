import numpy as np

from osu_vision.control.command import Command, Schedule
from osu_vision.learned.journal import FACTS, FLASHLIGHT, Journal, View


def plan(from_ms, x, press_at=None, length=64):
    return Schedule(
        from_ms,
        [
            Command(
                x + tick,
                50,
                press_at is not None and tick >= press_at,
                int(press_at is not None and tick >= press_at),
            )
            for tick in range(length)
        ],
    )


def test_only_what_was_carried_out_counts():
    """The newer plan never carries out the press of the older one."""
    journal = Journal()
    journal.settle(100)
    journal.promise(plan(100, 0, press_at=30))
    begin, fresh = journal.settle(120)
    assert (begin, fresh, journal.position) == (120, [], 19 + 50j)
    journal.promise(plan(120, 200))
    _, fresh = journal.settle(150)
    assert not fresh
    assert journal.count == 0
    assert journal.position == 229 + 50j


def test_a_press_is_known_with_its_time_and_place():
    journal = Journal()
    journal.settle(100)
    journal.promise(plan(100, 0, press_at=30))
    _, fresh = journal.settle(140)
    assert [(press.at_ms, press.spot) for press in fresh] == [(130, 30 + 50j)]
    assert journal.held


def test_the_past_stays_as_it_was():
    """A picture that came in quickly cannot change what already happened."""
    journal = Journal()
    journal.settle(100)
    journal.promise(plan(100, 0))
    journal.settle(130)
    assert journal.settle(125) == (130, [])


def test_the_cursor_rests_when_nothing_was_planned():
    journal = Journal()
    journal.settle(100)
    journal.promise(plan(100, 0, press_at=0, length=10))
    journal.settle(300)
    assert journal.position == 9 + 50j
    assert not journal.held


def test_what_the_player_reads_about_itself_always_has_one_size():
    journal = Journal(flashlight=True)
    for begin in (100, 130, 160):
        begin, _ = journal.settle(begin)
        facts = journal.facts(View(begin - 20.0, begin, False, 18.0))
        assert facts.shape == (FACTS,)
        assert np.isfinite(facts).all()
        assert facts[FLASHLIGHT] == 1
        journal.promise(plan(begin, 0, press_at=3))
