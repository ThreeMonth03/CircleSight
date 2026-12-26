import numpy as np
import pytest
import torch

from osu_vision.control.command import Command, Schedule
from osu_vision.frame import HEIGHT, WIDTH
from osu_vision.learned import journal as own_facts
from osu_vision.learned import notes
from osu_vision.learned.answer import (
    BIN_MS,
    BINS,
    KNOTS,
    NOTED,
    PATH_UNIT_PX,
    Answer,
    carry_out,
)
from osu_vision.learned.journal import Journal, View
from osu_vision.learned.network import PER_HEAD, PlayerShape
from osu_vision.perception.reading import Detection, Way
from osu_vision.training import checkpoint
from osu_vision.training.lessons import write_down
from osu_vision.training.loop import Pace, run
from osu_vision.training.player import (
    Lessons,
    Settings,
    Trainer,
    batches_from,
    beside,
    judge,
    mirror,
    player_loss,
    press_chances,
)

SETTINGS = Settings(
    rounds=2,
    chunks=2,
    batches=2,
    games=2,
    pictures=5,
    device="cpu",
    shape=PlayerShape(width=PER_HEAD, heads=1, depth=1, pictures=5),
)


def a_file(path, games=3, length=12, hidden=False):
    rng = np.random.default_rng(1)
    count = games * length
    rows = notes.HEADS + notes.BALLS
    table = rng.random((count, rows, notes.FACTS)).astype(np.float32)
    table[..., notes.HIDDEN] = hidden
    np.savez(
        path,
        when=20.0 * np.arange(count),
        table=table,
        own=rng.random((count, own_facts.FACTS)).astype(np.float32),
        path=rng.normal(0, 5, (count, KNOTS, 2)).astype(np.float32),
        press=rng.uniform(-50, 150, (count, NOTED)).astype(np.float32),
        keys=(rng.random((count, KNOTS)) < 0.5).astype(np.float32),
        length=np.array([length] * games),
    )
    return path


@pytest.fixture
def lessons(tmp_path):
    known = Lessons()
    known.add(a_file(tmp_path / "file.npz"))
    return known


def learn(trainer, lessons, path=None, stop_after=None):
    chunks = (
        batches_from(lessons, SETTINGS, (number,))
        for number in range(trainer.done, SETTINGS.all_chunks)
    )
    held = batches_from(lessons, SETTINGS, (99,))
    return run(
        trainer,
        chunks,
        lambda: trainer.examine(held),
        Pace(SETTINGS.all_chunks, report_every=1),
        lambda: checkpoint.save(path, trainer.state()),
        lambda: trainer.done == stop_after,
    )


def test_an_interrupted_run_ends_exactly_like_an_uninterrupted_one(
    tmp_path, lessons
):
    whole = Trainer(SETTINGS)
    assert learn(whole, lessons)
    path = tmp_path / "run.ckpt"
    assert not learn(Trainer(SETTINGS), lessons, path, stop_after=2)
    resumed = Trainer(SETTINGS)
    resumed.restore(checkpoint.load(path))
    assert learn(resumed, lessons, path)
    expected, actual = whole.trained(), resumed.trained()
    for name, value in expected.state_dict().items():
        assert torch.equal(value, actual.state_dict()[name]), name


def test_no_lesson_runs_from_one_game_into_the_next(tmp_path):
    known = Lessons()
    known.add(a_file(tmp_path / "file.npz", games=2, length=6))
    drawn = known.draw(np.random.default_rng(0), games=40, pictures=5)
    assert (np.diff(drawn["when"]) == 20).all()
    assert (drawn["when"][:, 0] == 0).all()


def test_games_with_hidden_are_read_more_often(tmp_path):
    known = Lessons(hidden_weight=3.0)
    known.add(a_file(tmp_path / "plain.npz"))
    known.add(a_file(tmp_path / "hidden.npz", hidden=True))
    drawn = known.draw(np.random.default_rng(0), games=600, pictures=5)
    share = drawn["table"][:, 0, 0, notes.HIDDEN].mean()
    assert share == pytest.approx(0.75, abs=0.06)


def _part(x_sign, y_sign):
    """The same moment, and the same turned around the middle."""

    def spot(x, y):
        return (
            x if x_sign > 0 else WIDTH - 1 - x,
            y if y_sign > 0 else HEIGHT - 1 - y,
        )

    turned = complex(x_sign, 0), complex(0, y_sign)

    def step(value):
        return value.real * turned[0] + value.imag * turned[1]

    way = Way((step(30 + 5j), step(60 - 40j)), 1.0, True)
    heads = [Detection(*spot(40, 60), 1.0, 0.4, way=way, is_slider=True)]
    log = Journal()
    log.settle(100)
    commands = [
        Command(*spot(100 + t, 90 - 0.5 * t), t > 20, int(t > 20))
        for t in range(64)
    ]
    log.promise(Schedule(100, commands))
    log.settle(140)
    shown = [
        Command(*spot(140 + 2 * t, 70 + t), t > 30, 1 + (t > 30))
        for t in range(100)
    ]
    path, press, keys = write_down(shown, 115.0, 140, log)
    own = log.facts(View(115.0, 140, False, 18.0))
    return {
        "table": notes.note_table(heads, []),
        "own": own,
        "path": path,
        "press": press,
        "keys": keys,
    }


@pytest.mark.parametrize("axis", [0, 1])
def test_a_mirrored_lesson_is_that_of_a_mirrored_game(axis):
    part = _part(1, 1)
    mirror(part, axis)
    wanted = _part(*((-1, 1) if axis == 0 else (1, -1)))
    part["table"][1:], wanted["table"][1:] = 0, 0  # Nothing is there.
    for name, value in wanted.items():
        assert part[name] == pytest.approx(value, abs=1e-4), name


def test_what_is_written_down_can_be_carried_out_again():
    """An answer that says just this moves and presses as the teacher did."""
    log = Journal()
    log.settle(1020)
    here = log.position
    shown = [
        Command(here.real + 0.02 * t**2, here.imag, t >= 31, int(t >= 31))
        for t in range(100)
    ]
    path, press, keys = write_down(shown, 1000.0, 1020, log)
    assert press.tolist() == [51, -1]
    odds = press_chances(torch.from_numpy(press)).clamp_min(1e-9).log()
    answer = Answer(path / PATH_UNIT_PX, odds.numpy(), 20 * keys - 10)
    done = carry_out(answer, 1000.0, 1020, log)
    first = next(t for t, command in enumerate(done) if command.pressed)
    assert first == pytest.approx(31, abs=1)
    assert done[50].x == pytest.approx(shown[50].x, abs=4)


def an_answer(path, at_ms, second=BINS - 1):
    odds = torch.full((1, 1, NOTED, BINS), -9.0)
    odds[..., 0, round(at_ms / BIN_MS)] = 9
    odds[..., 1, second] = 9
    return path / PATH_UNIT_PX, odds, torch.full((1, 1, KNOTS), -9.0)


def own_row(waited_ms, radius_px):
    own = torch.zeros(1, 1, own_facts.FACTS)
    own[..., own_facts.WAITED] = waited_ms / own_facts.UNIT
    own[..., own_facts.RADIUS] = radius_px / own_facts.RADIUS_UNIT_PX
    return own


def test_the_loss_is_least_for_the_answer_of_the_teacher():
    path, press = torch.zeros(1, 1, KNOTS, 2), torch.tensor([[[40.0, -1.0]]])
    own, keys = own_row(20.0, 20.0), torch.zeros(1, 1, KNOTS)

    def loss(*answer):
        return player_loss(an_answer(*answer), own, path, press, keys)

    right = loss(path, 40)
    assert right < loss(path, 60)
    assert right < loss(path, 40, 30)
    assert right < loss(path + 16, 40)
    judged = [judge(an_answer(path, at), own, path, press) for at in (40, 60)]
    assert [one["press_right"] for one in judged] == [1, 0]


def test_a_press_before_the_cursor_is_there_costs_more_than_one_after():
    """The cursor flies to the note, arrives with the press, and stays."""
    own, press = own_row(0.0, 20.0), torch.tensor([[[32.0, -1.0]]])
    flight = torch.tensor([20.0, 40, 60, 80, 80, 80, 80, 80])
    path = torch.stack([flight, torch.zeros(KNOTS)], -1)[None, None]

    def cost(way, at_ms):
        told, odds, _ = an_answer(way, at_ms)
        odds = odds[..., 0, :].log_softmax(-1)
        return beside(told * PATH_UNIT_PX, odds, own, path, press).item()

    assert cost(path, 32) == pytest.approx(0, abs=1e-3)
    assert cost(path, 40) == pytest.approx(0, abs=1e-3)  # Late, but on it.
    assert cost(path, 24) == pytest.approx(0.6, abs=0.01)  # One radius off.
    # A cursor that is late is no harm if the press waits for it.
    late = torch.cat([torch.zeros(1, 1, 1, 2), path[..., :-1, :]], -2)
    assert cost(late, 32) > 0.5
    assert cost(late, 40) == pytest.approx(0, abs=1e-3)


def test_no_press_soon_costs_nothing_beside():
    own, path = own_row(0.0, 20.0), torch.zeros(1, 1, KNOTS, 2)
    _, odds, _ = an_answer(path, 30)
    odds = odds[..., 0, :].log_softmax(-1)
    for never in (-1.0, 150.0):
        press = torch.tensor([[[never, -1.0]]])
        assert beside(path + 99, odds, own, path, press) == 0
