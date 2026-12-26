"""Turn the trained networks into files that Windows runs without PyTorch."""

from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import torch
from torch.onnx._internal.torchscript_exporter import onnx_proto_utils

from osu_vision.frame import HEIGHT, HISTORY_LAGS_MS, WIDTH
from osu_vision.learned import journal, notes
from osu_vision.learned.network import PlayerNetwork, Step, load_player
from osu_vision.learned.torch_player import room_of
from osu_vision.paths import DETECTOR, PLAYER, RINGS
from osu_vision.perception.detector import ObjectDetector, load_detector
from osu_vision.perception.ring_network import RingNetwork, load_rings
from osu_vision.perception.rings import ANGLES, RADII


class FromBytes(torch.nn.Module):
    """A network that takes pictures as they are in memory.

    ONNX Runtime converts them faster than NumPy does.
    """

    def __init__(self, network: torch.nn.Module):
        super().__init__()
        self.network = network

    def forward(self, pictures):
        return self.network(pictures.permute(0, 3, 1, 2).float() / 255)


def _write(
    model: torch.nn.Module, examples: tuple, output: Path, **names
) -> None:
    # The last step of the exporter only serves custom operators, which these
    # networks lack, and is all that would need the `onnx` package.
    skip = patch.object(
        onnx_proto_utils, "_add_onnxscript_fn", lambda model, *_: model
    )
    with skip, warnings.catch_warnings():
        # It announces its successor, which needs more packages.
        warnings.simplefilter("ignore")
        torch.onnx.export(
            model.eval(),
            examples,
            str(output),
            opset_version=17,
            dynamo=False,
            **names,
        )


def export(model: ObjectDetector, output: Path) -> None:
    """Write the network, and next to it the facts it cannot hold."""
    channels = 3 * len(model.shape.lags_ms)
    example = torch.zeros(1, HEIGHT, WIDTH, channels, dtype=torch.uint8)
    _write(FromBytes(model), (example,), output)
    facts = {
        "lags_ms": model.shape.lags_ms,
        "approach_bias": model.approach_bias.tolist(),
    }
    _remember(output, facts)


def _remember(output: Path, facts: dict) -> None:
    output.with_suffix(".json").write_text(json.dumps(facts))


def export_rings(model: RingNetwork, output: Path) -> None:
    """Write a network that takes any number of pictures at once."""
    channels = 3 * len(HISTORY_LAGS_MS)
    example = torch.zeros(2, ANGLES, RADII, channels, dtype=torch.uint8)
    _write(
        FromBytes(model),
        (example,),
        output,
        input_names=["pictures"],
        output_names=["odds"],
        dynamic_axes={"pictures": {0: "places"}, "odds": {0: "places"}},
    )
    _remember(output, {"faded_bias": model.faded_bias.tolist()})


def export_player(network: PlayerNetwork, output: Path) -> None:
    """Write one step of the player, which gets its memory every time."""
    room = room_of(network)
    parts = [
        f"{kind}_{number}"
        for kind in ("keys", "values")
        for number in range(room.depth)
    ]
    memory = [torch.zeros(room.heads, 40, room.per_head) for _ in parts]
    examples = (
        torch.zeros(1),
        torch.zeros(3, notes.FACTS),
        torch.tensor([0, 0, 1]),
        torch.zeros(journal.FACTS),
        torch.arange(40) < 30,
        *memory,
    )
    _write(
        Step(network),
        examples,
        output,
        input_names=["when", "table", "balls", "own", "taken", *parts],
        dynamic_axes={
            "table": {0: "notes"},
            "balls": {0: "notes"},
            "taken": {0: "remembered"},
            **{part: {1: "remembered"} for part in parts},
        },
    )
    _remember(output, asdict(room))


def main(arguments: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="osu_lab.py export", description=__doc__
    )
    parser.add_argument("--detector", type=Path, default=DETECTOR)
    parser.add_argument("--rings", type=Path, default=RINGS)
    parser.add_argument("--player", type=Path, default=PLAYER)
    args = parser.parse_args(arguments)
    export(
        load_detector(args.detector, "cpu"), args.detector.with_suffix(".onnx")
    )
    export_rings(
        load_rings(args.rings, "cpu"), args.rings.with_suffix(".onnx")
    )
    export_player(
        load_player(args.player, "cpu"), args.player.with_suffix(".onnx")
    )
    for path in (args.detector, args.rings, args.player):
        print(path.with_suffix(".onnx"))
