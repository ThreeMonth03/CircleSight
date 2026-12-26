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
    pictures: int  # So many earlier ones,
    longest_ms: float  # but none that is older than this.
    per_head: int


class Mind:
    """Answers picture after picture of one game."""

    def __init__(self, step: Step, room: Room):
        self._step, self._room = step, room
        nothing = room.depth, room.heads, 0, room.per_head
        self._keys = np.zeros(nothing, np.float32)
        self._values = np.zeros(nothing, np.float32)
        # When each picture in there was taken, and its number of seats.
        self._taken: deque[tuple[float, int]] = deque()
        self._first_ms: float | None = None

    def __call__(
        self, captured_ms: float, table: np.ndarray, own: np.ndarray
    ) -> Answer:
        if self._first_ms is None:
            self._first_ms = captured_ms
        self._forget(captured_ms)
        when = np.array([captured_ms - self._first_ms], np.float32)
        rows = np.flatnonzero(table[:, 0])
        balls = (rows >= HEADS).astype(np.int64)
        path, press, held, keys, values = self._step(
            when, table[rows], balls, own, self._keys, self._values
        )
        self._taken.append((captured_ms, 1 + len(rows)))
        self._keys = np.concatenate([self._keys, keys], 2)
        self._values = np.concatenate([self._values, values], 2)
        return Answer(path, press, held)

    def _forget(self, now_ms: float) -> None:
        """Drop the earlier pictures that are too many or too old by now."""
        seats = 0
        while self._taken and (
            len(self._taken) > self._room.pictures
            or now_ms - self._taken[0][0] > self._room.longest_ms
        ):
            seats += self._taken.popleft()[1]
        if seats:
            self._keys = self._keys[:, :, seats:]
            self._values = self._values[:, :, seats:]
