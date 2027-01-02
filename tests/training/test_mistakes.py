from dataclasses import replace

import numpy as np
import pytest

from osu_vision.datasets import library
from osu_vision.datasets.beatmap import CIRCLE, Chart, HitObject
from osu_vision.datasets.patterns import practice_chart
from osu_vision.training.lessons import Job, _to_review, review, sample_piece
from osu_vision.training.mistakes import (
    ONE_PLACE_MS,
    Place,
    around,
    draw_place,
    note_down,
    places_lost,
)

GAP_MS, NOTES = 300.0, 100


@pytest.fixture
def chart():
    times = GAP_MS * np.arange(NOTES)
    notes = [HitObject(CIRCLE, 100, 100, at, at) for at in times]
    return Chart("test", 4.0, 9.0, 8.0, notes)


def results(*lost):
    found = np.full(NOTES, 300)
    found[list(lost)] = 0
    return found


def test_misses_close_together_are_one_place(chart):
    apart = int(ONE_PLACE_MS / GAP_MS) + 1
    lost = results(10, 11, 12, 12 + apart)
    assert places_lost(chart, lost) == [10 * GAP_MS, (12 + apart) * GAP_MS]


def test_a_game_that_was_far_too_hard_teaches_nothing(chart):
    assert places_lost(chart, results(*range(10, 30))) == []


def test_what_the_hands_did_wrong_is_no_mistake_of_the_player(chart):
    lost = results(10, 50)
    assert places_lost(chart, lost, [10 * GAP_MS - 200]) == [50 * GAP_MS]


def test_every_game_is_reviewed_as_often_however_much_was_lost(tmp_path):
    many = [Place("train", (1, 2), 100.0 * at) for at in range(9)]
    note_down(tmp_path / "0000.npz", many)
    note_down(tmp_path / "0001.npz", [Place("train", (1, 3), 50.0)])
    rng = np.random.default_rng(0)
    drawn = [draw_place((tmp_path,), rng) for _ in range(400)]
    assert 0.4 < np.mean([place.seed == (1, 3) for place in drawn]) < 0.6
    assert len(set(drawn)) == 10


def test_without_mistakes_there_is_nothing_to_review(tmp_path):
    assert draw_place((tmp_path,), np.random.default_rng(0)) is None


def test_the_place_lies_inside_of_what_is_practised(chart):
    rng = np.random.default_rng(0)
    for _ in range(50):
        part = around(chart, 50 * GAP_MS, rng)
        times = [note.start_ms for note in part.objects]
        assert times[0] < 50 * GAP_MS - 3500 < 50 * GAP_MS + 2500 < times[-1]
        assert len(times) < 50


def drawn_chart(entry):
    """In place of a downloaded one, which not every computer has."""
    return practice_chart("mixed", np.random.default_rng(entry.map), 90)


def test_a_review_plays_the_chart_again(tmp_path, monkeypatch):
    """Also of a game that was played when others were being reviewed."""
    monkeypatch.setattr(library, "read", drawn_chart)
    note_down(tmp_path / "0000.npz", [Place("train", (1, 2), 0.0)])
    job = Job(tmp_path / "0001.npz", "train", (5, 0), 1, review=(tmp_path,))
    seed = next(
        (5, 0, number)
        for number in range(99)
        if _to_review(job, (5, 0, number)) is None
    )
    played = sample_piece("train", np.random.default_rng(seed))
    at_ms = played.chart.objects[-1].start_ms
    again = review(Place("train", seed, at_ms), np.random.default_rng(1))
    assert again.mods == played.mods
    times = [note.start_ms for note in played.chart.objects]
    practised = [note.start_ms for note in again.chart.objects]
    assert practised == times[-len(practised) :]
    assert replace(again.chart, objects=[]) == replace(
        played.chart, objects=[]
    )
