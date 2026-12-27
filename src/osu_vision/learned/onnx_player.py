"""Run a trained player with ONNX Runtime, for a computer without PyTorch."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime  # pyright: ignore[reportMissingImports] - Windows only

from osu_vision.learned.mind import Mind, Room

# It is small, and its memory would have to travel to a graphics card and back.
PROVIDERS = ["CPUExecutionProvider"]
THREADS = 4


class OnnxPlayer:
    def __init__(self, path: Path):
        self._room = Room(**json.loads(path.with_suffix(".json").read_text()))
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = THREADS
        self._session = onnxruntime.InferenceSession(
            str(path), options, providers=PROVIDERS
        )
        self._names = [given.name for given in self._session.get_inputs()]

    def begin(self) -> Mind:
        return Mind(self._run, self._room)

    def _run(self, *given: np.ndarray) -> tuple[np.ndarray, ...]:
        named = dict(zip(self._names, given, strict=True))
        return tuple(self._session.run(None, named))
