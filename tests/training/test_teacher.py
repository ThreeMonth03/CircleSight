import math
from dataclasses import replace

import numpy as np
import pytest

from osu_vision.control.command import Schedule
from osu_vision.datasets.beatmap import CIRCLE, HitObject
from osu_vision.datasets.patterns import (
    EASY,
    OWN_LEVEL,
    Difficulty,
    practice_chart,
    with_doubles,
)
from osu_vision.datasets.stacking import stacked
from osu_vision.datasets.style import fit_chart, lab_style
from osu_vision.learned.answer import APART_MS, BESIDE_PX, LENGTH_MS
from osu_vision.learned.journal import CENTRE, Journal
from osu_vision.simulation.game import GREAT, Game
from osu_vision.simulation.session import CLOCK_MS, Delays, Moment, run
from osu_vision.training import teacher
from osu_vision.training.teacher import Shake, Slip, Teacher, UnsteadyHands


def a_game(family="mixed", flashlight=False):
    rng = np.random.default_rng(3)
    level = OWN_LEVEL.get(family, EASY)
    chart = practice_chart(family, rng, 8, level, Difficulty(9, 4))
    style = lab_style(rng, chart)
    return Game(stacked(fit_chart(chart, style)), style, rng, flashlight)


def a_stream(gap_ms, notes):
    game = a_game("jump")
    times = 1000 + gap_ms * np.arange(notes)
    objects = [
        HitObject(CIRCLE, 256 + 60 * math.sin(i / 4), 192, time, time)
        for i, time in enumerate(times.tolist())
    ]
    chart = replace(game.chart, objects=objects)
    return Game(chart, game.style, np.random.default_rng(3), False)


def play(
    game,
    shake=None,
    lost=lambda _now: False,
    pressed=None,
    slips=None,
    delays=None,
):
    """The teacher plays, except for the pictures that are lost.

    Between the two moments of `slips` its hands may get ahead.
    """
    slip = Slip(np.random.default_rng(6))
    shows, journal = Teacher(game, game.light is not None), Journal()
    rng = np.random.default_rng(4)
    hands = UnsteadyHands(shake, rng) if shake else None

    def decide(moment):
        begin, _ = journal.settle(
            math.ceil(moment.captured_ms + moment.reaction_ms)
        )
        shows.take_up(moment, begin, journal)
        if hands:
            commands = hands.carry_out(shows, begin, LENGTH_MS)
        else:
            commands = shows.show(begin, LENGTH_MS)
        if lost(moment.now_ms):
            stays = commands[0]
            commands = [stays] * LENGTH_MS
        if slips and slips[0] < moment.now_ms < slips[1]:
            commands = slip.carry_out(shows, begin, LENGTH_MS) or commands
        plan = Schedule(begin, commands)
        journal.promise(plan)
        if pressed is not None:
            pressed.update(press.at_ms for press in journal.presses)
        return plan

    run(game, delays or Delays(), np.random.default_rng(5), decide)
    return game.report()


@pytest.mark.parametrize(
    "family", ["mixed", "stream", "pair", "extreme slider", "maze"]
)
def test_it_plays_nearly_perfectly(family):
    report = play(a_game(family))
    assert report["miss"] == 0
    assert report["accuracy"] > 0.99


@pytest.mark.parametrize("family", ["jump", "stream", "tech"])
def test_it_hits_both_notes_of_every_double_tap(family):
    rng = np.random.default_rng(3)
    for _ in range(3):
        chart = practice_chart(family, rng, 8, EASY, Difficulty(9, 4))
        style = lab_style(rng, chart)
        chart = stacked(fit_chart(with_doubles(chart, rng), style))
        assert play(Game(chart, style, rng, False))["miss"] == 0


def test_it_does_not_stop_in_a_long_and_very_fast_stream():
    """More notes behind it than it looks at must not hide those ahead."""
    assert play(a_stream(47.0, notes=130))["miss"] == 0


def test_what_is_overdue_is_pressed_no_faster_than_the_player_can():
    """It shows only what can be done, and still gets back into the stream."""
    game, pressed = a_stream(15.0, notes=200), set()
    play(game, lost=lambda now: 2000 < now < 2080, pressed=pressed)
    assert np.diff(sorted(pressed)).min() >= APART_MS
    times = np.array([obj.start_ms for obj in game.chart.objects])
    assert (game.results[times > 2600] == GREAT).all()


def test_it_goes_on_from_wherever_the_hands_got_to():
    """For half a second nothing it says is done; then it recovers."""
    game = a_game("jump")
    middle = game.chart.objects[len(game.chart.objects) // 2].start_ms
    play(game, lost=lambda now: middle < now < middle + 500)
    times = np.array([obj.start_ms for obj in game.chart.objects])
    assert (game.results[times < middle] == GREAT).all()
    assert (game.results[times > middle + 800] == GREAT).all()
    assert (game.results != GREAT).any()


@pytest.mark.parametrize("family", ["extreme slider", "maze"])
def test_a_key_that_went_up_on_a_slider_goes_down_again(family):
    """Pictures come so seldom that plans run out before the next is there."""
    seldom = Delays(fps=25, jitter_ms=14, wait_ms=40, think_ms=25)
    report = play(a_game(family), delays=seldom)
    assert report["miss"] == 0
    assert report["checks_missed"] <= 0.1 * report["checks"]


def test_it_shows_how_to_get_back_into_time_after_a_slip(monkeypatch):
    monkeypatch.setattr(teacher, "SLIP_CHANCE", 1.0)
    game = a_stream(gap_ms=60.0, notes=50)
    play(game, slips=(1500, 2300))
    times = np.array([obj.start_ms for obj in game.chart.objects])
    early = game.errors[(times > 1700) & (times < 2200)]
    assert np.median(early) == pytest.approx(-60, abs=8)
    after = game.errors[times > 2600]
    assert np.abs(after).max() < 10


def test_hands_only_slip_in_a_fast_run(monkeypatch):
    monkeypatch.setattr(teacher, "SLIP_CHANCE", 1.0)
    game = a_stream(gap_ms=200.0, notes=10)
    assert play(game, slips=(0, 9000))["accuracy"] == 1


def test_unsteady_hands_make_mistakes_but_not_only():
    report = play(a_game("jump"), Shake(late=1.0, late_ms=25.0))
    assert 0.7 < report["accuracy"] < 0.99


def test_with_flashlight_it_knows_only_what_the_light_has_shown():
    game = a_game("jump", flashlight=True)
    first = game.chart.objects[0]
    note = game.style.to_pixels((first.x, first.y))
    now = first.start_ms - 0.5 * game.chart.preempt_ms
    waiting = []
    for light in (note + 200, note):
        game.light = light
        teacher, journal = Teacher(game, flashlight=True), Journal()
        begin, _ = journal.settle(int(now + CLOCK_MS) + 40)
        moment = Moment(now, now + 17 + CLOCK_MS, 23.0)
        teacher.take_up(moment, begin, journal)
        waiting.append(len(teacher._queue))
    assert waiting[0] == 0
    assert waiting[1] >= 1


def test_it_waits_beside_the_middle_where_a_spinner_may_show_up(monkeypatch):
    """With Hidden a spinner is but a dot, which the cursor would cover."""
    game = a_game("jump")
    objects = [
        HitObject(CIRCLE, 256, 192, time, time) for time in (1500.0, 3000.0)
    ]
    chart = replace(game.chart, objects=objects)
    game = Game(chart, game.style, np.random.default_rng(3), False)
    places = []
    acts = game.act

    def watch(now_ms, command):
        places.append((now_ms, abs(complex(command.x, command.y) - CENTRE)))
        acts(now_ms, command)

    monkeypatch.setattr(game, "act", watch)
    play(game)
    assert (game.results == GREAT).all()
    begins = places[0][0] + 250  # The hands start out in the middle.
    waiting = [
        away
        for now_ms, away in places
        if begins < now_ms < 1200 or 1700 < now_ms < 2700 or now_ms > 3200
    ]
    assert len(waiting) > 1000
    assert min(waiting) > 0.9 * BESIDE_PX
