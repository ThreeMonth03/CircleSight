import numpy as np
import pytest
import torch

from osu_vision.learned import journal, notes
from osu_vision.learned.mind import Memory, Mind, Room
from osu_vision.learned.network import (
    PER_HEAD,
    PlayerNetwork,
    PlayerShape,
    load_player,
    save_player,
    taught_more,
)
from osu_vision.learned.torch_player import TorchPlayer

PICTURES = 6


def a_player(folder, depth=2, longest_ms=1e6, unsure=notes.UNSURE):
    torch.manual_seed(1)
    shape = PlayerShape(
        PER_HEAD, 1, depth, PICTURES, longest_ms, unsure=unsure
    )
    network = PlayerNetwork(shape)
    # A new network does not move at all, which would hide differences.
    torch.nn.init.normal_(network.path.weight)
    save_player(folder / "player.pt", network)
    return folder / "player.pt"


@pytest.fixture
def path(tmp_path):
    return a_player(tmp_path)


def a_game(pictures, seed=0):
    rng = np.random.default_rng(seed)
    times = 5000 + 22.0 * np.arange(pictures) + rng.uniform(0, 5, pictures)
    rows = notes.CERTAIN + notes.UNSURE
    table = rng.random((pictures, rows, notes.FACTS)).astype(np.float32)
    table[..., 0] = rng.random((pictures, rows)) < 0.5
    own = rng.random((pictures, journal.FACTS)).astype(np.float32)
    return times, table, own


def play(mind: Mind, game):
    return [mind(float(at), *rest) for at, *rest in zip(*game, strict=True)]


@pytest.mark.parametrize("longest_ms", [1e6, 70.0])
def test_picture_by_picture_it_answers_as_in_training(tmp_path, longest_ms):
    path = a_player(tmp_path, longest_ms=longest_ms)
    times, table, own = a_game(PICTURES)
    answers = play(TorchPlayer(path).begin(), (times, table, own))
    since = torch.from_numpy(times - times[0]).float()
    with torch.no_grad():
        whole = load_player(path, "cpu")(
            since[None],
            torch.from_numpy(table)[None],
            torch.from_numpy(own)[None],
        )
    for told, part in zip(whole, ("path", "press", "keys"), strict=True):
        steps = np.stack([getattr(answer, part) for answer in answers])
        assert steps == pytest.approx(told[0].numpy(), abs=1e-4)


@pytest.mark.parametrize(("more", "known"), [(1, True), (2, False)])
def test_it_remembers_as_many_pictures_as_it_has_room_for(
    tmp_path, more, known
):
    """With one block, as deeper ones hand on what they heard."""
    player = TorchPlayer(a_player(tmp_path, depth=1))
    game = a_game(PICTURES + more)
    before = play(player.begin(), game)[-1].press
    game[1][0, :, 3] += 1  # Something else in the very first picture.
    change = np.abs(play(player.begin(), game)[-1].press - before).max()
    assert (change > 1e-4) == known


@pytest.mark.parametrize(("apart_ms", "known"), [(60.0, True), (90.0, False)])
def test_with_few_pictures_per_second_it_forgets_by_the_clock(
    tmp_path, apart_ms, known
):
    player = TorchPlayer(a_player(tmp_path, depth=1, longest_ms=250.0))
    _, table, own = a_game(5)
    game = apart_ms * np.arange(5), table, own
    before = play(player.begin(), game)[-1].press
    table[0, :, 3] += 1  # Four pictures ago.
    change = np.abs(play(player.begin(), game)[-1].press - before).max()
    assert (change > 1e-4) == known


def test_games_do_not_share_a_memory(path):
    player, game = TorchPlayer(path), a_game(3)
    first = play(player.begin(), game)[-1].press
    play(player.begin(), a_game(3, seed=1))
    assert play(player.begin(), game)[-1].press == pytest.approx(first)


def test_another_kind_of_checkpoint_is_refused(tmp_path):
    torch.save({"model": {}, "task": "detector"}, tmp_path / "other.pt")
    with pytest.raises(ValueError, match="player"):
        load_player(tmp_path / "other.pt", "cpu")


def test_a_memory_that_is_full_grows_and_reuses_what_was_forgotten():
    memory = Memory(Room(2, 1, PICTURES, 1e6, PER_HEAD))
    begun = len(memory.taken)

    def seats_for(count, value):
        new = np.full((2, 1, count, PER_HEAD), value, np.float32)
        return memory.write(new, -new)

    first, second = seats_for(begun - 1, 1.0), seats_for(3, 2.0)
    assert len(memory.taken) > begun
    assert not set(first) & set(second)
    for part, sign in zip(memory.parts, (1, 1, -1, -1), strict=True):
        assert (part[:, first] == sign).all()
        assert (part[:, second] == 2 * sign).all()
    memory.taken[first] = False
    size = len(memory.taken)
    assert set(seats_for(5, 3.0)) <= set(first)
    assert len(memory.taken) == size


def test_an_older_player_does_not_mind_what_it_was_never_told(tmp_path):
    """Its first layers were narrower, and eight inputs were always empty."""
    path = a_player(tmp_path)
    stored = torch.load(path, weights_only=True)
    for name, fewer in (("note", notes.FACTS - notes.LEFT), ("own", 2)):
        weight = stored["model"][f"{name}.0.weight"]
        stored["model"][f"{name}.0.weight"] = weight[:, :-fewer].clone()
    torch.save(stored, path)
    times, table, own = a_game(PICTURES)
    known = play(TorchPlayer(path).begin(), (times, table, own))
    table[..., notes.LEFT :], own[:, journal.STAY] = 0, 0
    unknown = play(TorchPlayer(path).begin(), (times, table, own))
    for one, other in zip(known, unknown, strict=True):
        assert np.allclose(one.press, other.press)


def test_a_player_from_before_the_dots_keeps_the_time_that_is_left(tmp_path):
    path = a_player(tmp_path)
    stored = torch.load(path, weights_only=True)
    weight = stored["model"]["note.0.weight"]
    fewer = weight[:, : notes.DOTS.start - notes.FACTS].clone()
    stored["model"]["note.0.weight"] = fewer
    torch.save(stored, path)
    kept = load_player(path, "cpu").get_parameter("note.0.weight")
    assert torch.equal(kept[:, : fewer.shape[1]], fewer)
    assert not kept[:, fewer.shape[1] :].any()


def test_a_player_that_is_to_tell_more_presses_keeps_what_it_knows(tmp_path):
    before = load_player(a_player(tmp_path), "cpu")
    after = taught_more(before, before.shape.noted + 3, notes.UNSURE)
    game = a_game(PICTURES)
    given = [torch.from_numpy(part).float()[None] for part in game]
    with torch.no_grad():
        old, new = before(*given), after.eval()(*given)
    assert torch.equal(old[0], new[0])
    assert torch.equal(old[2], new[2])
    known = before.shape.noted
    assert new[1].shape[-2] == known + 3
    assert torch.equal(old[1], new[1][..., :known, :])
    assert torch.equal(new[1][..., known, :], old[1][..., -1, :])


def test_a_player_that_never_learned_of_unsure_notes_ignores_them(tmp_path):
    path = a_player(tmp_path, unsure=0)
    times, table, own = a_game(PICTURES)
    without = table.copy()
    without[:, notes.CERTAIN :] = 0
    for answer, other in zip(
        play(TorchPlayer(path).begin(), (times, table, own)),
        play(TorchPlayer(path).begin(), (times, without, own)),
        strict=True,
    ):
        assert np.array_equal(answer.press, other.press)


def test_a_player_learns_of_unsure_notes_without_forgetting(tmp_path):
    """At first it takes them for notes like any other."""
    before = load_player(a_player(tmp_path, unsure=0), "cpu")
    after = taught_more(before, before.shape.noted, notes.UNSURE).eval()
    times, table, own = a_game(PICTURES)
    table[:, : notes.UNSURE, 0] = 0
    moved = table.copy()
    moved[:, : notes.UNSURE] = table[:, notes.CERTAIN :]
    moved[:, notes.CERTAIN :] = 0
    given = [torch.from_numpy(part).float()[None] for part in (times, own)]
    with torch.no_grad():
        old, new = (
            network(given[0], torch.from_numpy(rows)[None], given[1])
            for network, rows in ((before, moved), (after, table))
        )
    torch.testing.assert_close(old[1], new[1], atol=1e-4, rtol=1e-4)
