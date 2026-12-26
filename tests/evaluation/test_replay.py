from osu_vision.control.command import Command, Schedule
from osu_vision.evaluation.replay import Replay


def plan(from_ms, press_at, count=0):
    """Commands for 60 ms, with one press at `press_at`."""
    ticks = range(from_ms, from_ms + 60)
    return Schedule(
        from_ms,
        [
            Command(tick, 0, tick >= press_at, count + (tick >= press_at))
            for tick in ticks
        ],
    )


def test_only_what_no_newer_plan_replaced_counts():
    played = Replay([], [], [])
    played.carry_out(plan(100, press_at=130), until_ms=120)
    played.carry_out(plan(120, press_at=140), until_ms=180)
    assert [press.at_ms for press in played.presses] == [140]
    assert [tick for tick, _, _ in played.path] == list(range(100, 180))


def test_a_press_that_an_older_plan_made_is_not_counted_again():
    played = Replay([], [], [])
    played.carry_out(plan(100, press_at=110), until_ms=120)
    played.carry_out(plan(120, press_at=0), until_ms=130)
    assert [press.at_ms for press in played.presses] == [110]
