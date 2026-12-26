import math

import numpy as np

from osu_vision.control.command import Command, Schedule
from osu_vision.datasets.beatmap import CIRCLE, Chart, HitObject
from osu_vision.datasets.style import lab_style
from osu_vision.simulation.game import GREAT, Game
from osu_vision.simulation.session import CLOCK_MS, Delays, run

TIMES = 1000, 1400, 1800
LENGTH = 100


def a_game():
    notes = [HitObject(CIRCLE, 100, 100, at, at) for at in TIMES]
    chart, rng = Chart("t", 4, 9, 8, notes), np.random.default_rng(0)
    return Game(chart, lab_style(rng, chart), rng)


def play(delays):
    """Someone who knows the chart, but whose answers come late."""
    game = a_game()
    x, y = game.style.to_pixels((100, 100))
    presses, begins = [], []

    def decide(moment):
        begin = math.ceil(moment.captured_ms + moment.reaction_ms)
        begins.append(begin - CLOCK_MS - moment.now_ms)
        commands = []
        for tick in range(begin, begin + LENGTH):
            since = [tick - CLOCK_MS - at for at in TIMES]
            down = any(0 <= ago < 60 for ago in since)
            count = sum(ago >= 0 for ago in since)
            commands.append(Command(x, y, down, count))
        return Schedule(begin, commands)

    run(game, delays, np.random.default_rng(1), decide, presses.append)
    return game, presses, begins


def test_a_plan_is_carried_out_on_time_in_spite_of_the_delays():
    game, presses, _ = play(Delays())
    assert list(game.results) == [GREAT] * 3
    assert presses == list(TIMES)


def test_a_picture_is_answered_for_later_than_it_was_taken():
    delays = Delays(screen_ms=17, wait_ms=22, think_ms=17, think_jitter_ms=2)
    _, _, begins = play(delays)
    assert min(begins) >= 17 + 17 + 4
    assert max(begins) <= 17 + 22 + 17 + 4 + 1
