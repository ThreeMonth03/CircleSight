"""The small network behind `rings`: unrolled pictures -> odds of lines."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from osu_vision.frame import HISTORY_LAGS_MS
from osu_vision.perception.detector import load_network
from osu_vision.perception.perception import Eyes
from osu_vision.perception.reading import BIAS_KNOTS
from osu_vision.perception.rings import (
    FADES,
    OTHER_FADED,
    OTHER_RING,
    RADII,
)

TASK, OLDER_TASK = "ring_reader_v4", "ring_reader_v3"
WIDTH, LINES = 32, OTHER_FADED + 1
NEVER = -20.0  # Odds of a line that a network has not learned to tell.
COARSE = 4  # Neighbouring radii that the view of the whole takes together.


def _halved(inputs, outputs):
    """Look around in both directions and keep every other angle."""
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, (5, 3), (2, 1), (2, 1), bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
    )


def _along(inputs, outputs, reach):
    return nn.Sequential(
        nn.Conv1d(inputs, outputs, reach, 1, reach // 2, bias=False),
        nn.BatchNorm1d(outputs),
        nn.ReLU(inplace=True),
    )


class RingNetwork(nn.Module):
    faded_bias: torch.Tensor  # Measured after training.

    def __init__(self):
        super().__init__()
        self.register_buffer("faded_bias", torch.zeros(len(BIAS_KNOTS)))
        self.around = nn.Sequential(
            _halved(3 * len(HISTORY_LAGS_MS), WIDTH),
            _halved(WIDTH, WIDTH),
            _halved(WIDTH, 2 * WIDTH),
            _halved(2 * WIDTH, 2 * WIDTH),
        )
        self.outwards = nn.Sequential(
            _along(6 * WIDTH, 3 * WIDTH, 5),
            _along(3 * WIDTH, 3 * WIDTH, 9),
        )
        self.lines = nn.Conv1d(3 * WIDTH, LINES, 5, 1, 2)
        # Start from "no line here", since almost every radius is empty.
        nn.init.constant_(self.lines.get_parameter("bias"), -4.0)
        # How far a note has faded shows near it, not where a ring would be.
        self.whole = nn.Sequential(
            nn.Conv1d(3 * WIDTH, 48, 1),
            nn.ReLU(inplace=True),
            nn.AvgPool1d(COARSE),
            nn.Flatten(),
            nn.Linear(48 * (RADII // COARSE), 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, len(FADES) * RADII),
        )

    def forward(self, x):
        x = self.around(x)
        # A ring is there from every angle: its faintest part counts too.
        x = torch.cat([x.mean(2), x.amax(2), x.amin(2)], 1)
        x = self.outwards(x)
        lines = list(self.lines(x).unbind(1))
        whole = self.whole(x).unflatten(1, (len(FADES), RADII)).unbind(1)
        for line, faded in zip(FADES, whole, strict=True):
            lines[line] = lines[line] + faded
        return torch.stack(lines, 1)


def save_rings(path, model: RingNetwork) -> None:
    torch.save({"model": model.state_dict(), "task": TASK}, path)


def _widened(weights: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """An older network, which never tells of the lines that came later."""
    fresh = RingNetwork().state_dict()
    for name in (
        "lines.weight",
        "lines.bias",
        "whole.6.weight",
        "whole.6.bias",
    ):
        old, new = weights[name], torch.zeros_like(fresh[name])
        new[: len(old)] = old
        weights[name] = new
    weights["lines.bias"][OTHER_RING:] = NEVER
    return weights


def load_rings(path, device) -> RingNetwork:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    weights = checkpoint["model"]
    if checkpoint.get("task") == OLDER_TASK:
        weights = _widened(weights)
    elif checkpoint.get("task") != TASK:
        raise ValueError(f"{path} is not a {TASK} checkpoint")
    model = RingNetwork().to(device)
    model.load_state_dict(weights)
    return model.eval()


class TorchRings:
    """A trained network as the reader that live code calls."""

    def __init__(self, model: RingNetwork, device):
        self._model, self._device = model.to(device).eval(), device
        self.faded_bias = model.faded_bias.cpu().numpy()

    def __call__(self, pictures: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(pictures).to(self._device).permute(0, 3, 1, 2)
        with torch.inference_mode():
            return self._model(x.float() / 255).cpu().numpy()


def load_eyes(detector, rings, device) -> Eyes:
    """Both networks from their checkpoints; `rings` may be None."""
    reader = TorchRings(load_rings(rings, device), device) if rings else None
    return Eyes(load_network(detector, device), reader)
