"""One game's memory of what it saw, whatever the network runs on."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from osu_vision.learned.answer import Answer
from osu_vision.learned.notes import HEADS

# When, notes, which of them are balls, own facts, keys, values -> path,
# presses, keys held, and the keys and values of the seats taken now.
Step = Callable[..., tuple[np.ndarray, ...]]


class Thinker(Protocol):
    """A trained player, before it has seen anything."""

    def begin(self) -> Mind: ...


@dataclass(frozen=True)
class Room:
    """What one player needs to remember."""

    depth: int
    heads: int
    pictures: int
    per_head: int


class Mind:
    """Answers picture after picture of one game."""

    def __init__(self, step: Step, room: Room):
        self._step, self._room = step, room
        nothing = room.depth, room.heads, 0, room.per_head
        self._keys = np.zeros(nothing, np.float32)
        self._values = np.zeros(nothing, np.float32)
        self._taken: deque[int] = deque()  # Seats of each picture in there.
        self._first_ms: float | None = None

    def __call__(
        self, captured_ms: float, table: np.ndarray, own: np.ndarray
    ) -> Answer:
        if self._first_ms is None:
            self._first_ms = captured_ms
        when = np.array([captured_ms - self._first_ms], np.float32)
        rows = np.flatnonzero(table[:, 0])
        balls = (rows >= HEADS).astype(np.int64)
        path, press, held, keys, values = self._step(
            when, table[rows], balls, own, self._keys, self._values
        )
        self._taken.append(1 + len(rows))
        full = len(self._taken) > self._room.pictures
        old = self._taken.popleft() if full else 0
        self._keys = np.concatenate([self._keys[:, :, old:], keys], 2)
        self._values = np.concatenate([self._values[:, :, old:], values], 2)
        return Answer(path, press, held)
