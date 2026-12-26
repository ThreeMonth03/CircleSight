import numpy as np
import pytest
import torch

from osu_vision.learned import journal, notes
from osu_vision.learned.mind import Mind
from osu_vision.learned.network import (
    PER_HEAD,
    PlayerNetwork,
    PlayerShape,
    load_player,
    save_player,
)
from osu_vision.learned.torch_player import TorchPlayer

PICTURES = 6


def a_player(folder, depth=2):
    torch.manual_seed(1)
    shape = PlayerShape(PER_HEAD, heads=1, depth=depth, pictures=PICTURES)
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
    rows = notes.HEADS + notes.BALLS
    table = rng.random((pictures, rows, notes.FACTS)).astype(np.float32)
    table[..., 0] = rng.random((pictures, rows)) < 0.5
    own = rng.random((pictures, journal.FACTS)).astype(np.float32)
    return times, table, own


def play(mind: Mind, game):
    return [mind(float(at), *rest) for at, *rest in zip(*game, strict=True)]


def test_picture_by_picture_it_answers_as_in_training(path):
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


def test_games_do_not_share_a_memory(path):
    player, game = TorchPlayer(path), a_game(3)
    first = play(player.begin(), game)[-1].press
    play(player.begin(), a_game(3, seed=1))
    assert play(player.begin(), game)[-1].press == pytest.approx(first)


def test_another_kind_of_checkpoint_is_refused(tmp_path):
    torch.save({"model": {}, "task": "detector"}, tmp_path / "other.pt")
    with pytest.raises(ValueError, match="player"):
        load_player(tmp_path / "other.pt", "cpu")
