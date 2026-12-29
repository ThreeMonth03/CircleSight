import pytest

from osu_vision.training.round import DOT, END, HEAD, Stop, best_round


def time_for(distance):
    return distance  # One pixel a millisecond.


def spots_of(visits):
    return [stop.spot for _, stop in visits]


def test_it_goes_to_and_fro_between_two_sliders():
    stops = [Stop(at, at, (at // 100 % 2) * 80, DOT) for at in (100, 200, 300)]
    visits = best_round(stops, 0, 0j, time_for)
    assert [at for at, _ in visits] == [100, 200, 300]


def test_what_is_worth_most_wins_where_not_all_can_be_reached():
    near, far = Stop(50, 50, 10, END), Stop(90, 90, -80, DOT)
    assert spots_of(best_round([near, far], 0, 0j, time_for)) == [-80]
    head = Stop(110, 110, 60, HEAD)
    chosen = spots_of(best_round([near, far, head], 0, 0j, time_for))
    assert chosen == [10, 60]


def test_a_place_that_lasts_can_be_left_early_for_the_next():
    long, after = Stop(60, 100, 0, END), Stop(150, 150, 90, END)
    visits = best_round([long, after], 0, 0j, time_for)
    assert [at for at, _ in visits] == [60, 150]


@pytest.mark.parametrize("stops", [[], [Stop(10, 10, 500, HEAD)]])
def test_there_may_be_nothing_that_can_be_reached(stops):
    assert best_round(stops, 0, 0j, time_for) == []
