import numpy as np

from osu_vision.evaluation.exam import Case, Rig, Table


def test_every_exam_is_the_same_for_everyone(tmp_path):
    case, rig = Case("mixed", "mixed"), Rig(tmp_path / "unused.pt")
    first, second = (Table.set_up(case, rig) for _ in range(2))
    assert np.array_equal(first.game.frame(5000), second.game.frame(5000))
