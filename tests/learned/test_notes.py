import numpy as np

from osu_vision.learned import notes
from osu_vision.learned.notes import note_table
from osu_vision.perception.reading import Detection


def test_a_ball_is_told_the_closest_dots_and_how_many_there_are():
    ball = Detection(100.0, 50.0, 1.0)
    dots = [complex(180, 50), complex(100, 34), complex(108, 50)]
    row = note_table([], [ball], dots=dots)[notes.HEADS]
    places = row[notes.DOTS].reshape(-1, 2) * notes.WAY_UNIT_PX
    assert np.allclose(places[:3], [(8, 0), (0, -16), (80, 0)])
    assert row[notes.DOTS.stop : notes.AGO].tolist() == [1, 1, 1, 0]


def test_circles_are_told_no_dots():
    circle = Detection(100.0, 50.0, 1.0, approach=0.5)
    table = note_table([circle], [], dots=[complex(108, 50)])
    assert not table[0, notes.DOTS.start :].any()


def test_it_tells_of_each_ball_how_long_it_still_runs():
    balls = [Detection(50, 60, 0.6), Detection(90, 60, 0.9)]
    table = note_table([], balls, running_ms=[250.0, None])
    rows = table[notes.HEADS : notes.HEADS + 2]
    assert rows[:, notes.PLACE].tolist() == [[90, 60], [50, 60]]
    assert rows[:, notes.LEFT].tolist() == [0, 0.25]
