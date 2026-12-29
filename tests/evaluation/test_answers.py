"""A stopped exam goes on, and never with the answers of another one."""

import pytest

from osu_vision.evaluation.answers import Answers


def _played(log):
    def sit(cases):
        for case in cases:
            log.append(case)
            yield {"case": case}

    return sit


def _stopped_after(count, path, exam):
    results = Answers(path, exam).complete("abcde", _played([]))
    return [next(results) for _ in range(count)]


def test_an_exam_goes_on_where_it_was_stopped(tmp_path):
    path, exam, log = tmp_path / "x", {"seed": 1}, []
    _stopped_after(2, path, exam)
    results = list(Answers(path, exam).complete("abcde", _played(log)))
    assert [result["case"] for result in results] == list("abcde")
    assert log == list("cde")


@pytest.mark.parametrize("other", ({"seed": 2}, {"seed": 1, "models": "new"}))
def test_another_exam_starts_from_the_beginning(tmp_path, other):
    path, log = tmp_path / "x", []
    _stopped_after(3, path, {"seed": 1})
    list(Answers(path, other).complete("abcde", _played(log)))
    assert log == list("abcde")


def test_a_line_that_was_cut_off_is_played_again(tmp_path):
    path, exam, log = tmp_path / "x", {"seed": 1}, []
    _stopped_after(3, path, exam)
    path.write_text(path.read_text()[:-6])
    list(Answers(path, exam).complete("abcde", _played(log)))
    assert log == list("cde")
    again = []
    list(Answers(path, exam).complete("abcde", _played(again)))
    assert not again
