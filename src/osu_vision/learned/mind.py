"""One game's memory of what it saw, whatever the network runs on."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from osu_vision.learned.answer import Answer

# When, notes, own facts, keys, values, which seats are filled -> path,
# presses, keys held, seats taken now, and their keys and values.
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
    seats: int
    per_head: int


class Mind:
    """Answers picture after picture of one game."""

    def __init__(self, step: Step, room: Room):
        self._step, self._room = step, room
        places = room.pictures * room.seats
        shape = room.depth, room.heads, places, room.per_head
        self._keys = np.zeros(shape, np.float32)
        self._values = np.zeros(shape, np.float32)
        self._filled = np.zeros(places, bool)
        self._count = 0
        self._first_ms = 0.0

    def __call__(
        self, captured_ms: float, table: np.ndarray, own: np.ndarray
    ) -> Answer:
        if not self._count:
            self._first_ms = captured_ms
        when = np.array([captured_ms - self._first_ms], np.float32)
        path, press, held, taken, keys, values = self._step(
            when, table, own, self._keys, self._values, self._filled
        )
        # The newest picture takes the place of the oldest.
        first = self._count % self._room.pictures * self._room.seats
        place = slice(first, first + self._room.seats)
        self._keys[:, :, place] = keys
        self._values[:, :, place] = values
        self._filled[place] = taken
        self._count += 1
        return Answer(path, press, held)
