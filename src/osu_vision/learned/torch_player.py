"""Run a trained player with PyTorch."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from osu_vision.learned import notes
from osu_vision.learned.mind import Mind, Room
from osu_vision.learned.network import (
    PER_HEAD,
    PlayerNetwork,
    Step,
    load_player,
)


def room_of(network: PlayerNetwork) -> Room:
    shape = network.shape
    return Room(
        shape.depth,
        shape.heads,
        shape.pictures,
        shape.longest_ms,
        PER_HEAD,
        notes.CERTAIN + shape.unsure,
    )


class TorchPlayer:
    """On the processor: one game is too little for a graphics card."""

    def __init__(self, path: Path):
        network = load_player(path, "cpu")
        self._step, self._room = Step(network), room_of(network)

    def begin(self) -> Mind:
        return Mind(self._run, self._room)

    def _run(self, *given: np.ndarray) -> tuple[np.ndarray, ...]:
        with torch.inference_mode():
            answer = self._step(*(torch.from_numpy(part) for part in given))
        return tuple(part.numpy() for part in answer)
