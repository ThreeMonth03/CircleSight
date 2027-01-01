"""One game's memory of what it saw, whatever the network runs on."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from osu_vision.learned.answer import Answer
from osu_vision.learned.notes import CERTAIN, kinds

# When, notes, the kind of each, own facts, which seats of the memory
# are taken, then its keys and values, block by block -> path, presses, keys
# held, and the keys and values of the seats taken now.
Step = Callable[..., tuple[np.ndarray, ...]]
SEATS_AT_ONCE = 512  # By so many the memory grows when it is full.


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
    rows: int = CERTAIN  # Of the table. It ignores those it never learned.


class Memory:
    """The keys and values of every seat, which stay where they were written.

    They carry their own time and place, so their order means nothing, and a
    new seat may take any that is free. Moving them together instead, several
    megabytes for every picture, took longer than the network itself.
    """

    def __init__(self, room: Room):
        self.taken = np.zeros(0, bool)
        self._shape = room.heads, SEATS_AT_ONCE, room.per_head
        # The keys of every block, then the values of every block.
        nothing = np.zeros((room.heads, 0, room.per_head), np.float32)
        self.parts = [nothing] * (2 * room.depth)
        self._grow()  # Not every runtime can look at a memory of no seats.

    def write(self, keys: np.ndarray, values: np.ndarray) -> np.ndarray:
        """Give each of these [depth, heads, seats, per_head] a seat."""
        while (free := np.flatnonzero(~self.taken)).size < keys.shape[2]:
            self._grow()
        seats = free[: keys.shape[2]]
        for part, new in zip(self.parts, (*keys, *values), strict=True):
            part[:, seats] = new
        self.taken[seats] = True
        return seats

    def _grow(self) -> None:
        more = np.zeros(self._shape, np.float32)
        self.parts = [np.concatenate([part, more], 1) for part in self.parts]
        self.taken = np.append(self.taken, np.zeros(SEATS_AT_ONCE, bool))


class Mind:
    """Answers picture after picture of one game."""

    def __init__(self, step: Step, room: Room):
        self._step, self._room = step, room
        self._memory = Memory(room)
        # When each picture in there was taken, and its seats.
        self._pictures: deque[tuple[float, np.ndarray]] = deque()
        self._first_ms: float | None = None

    def __call__(
        self, captured_ms: float, table: np.ndarray, own: np.ndarray
    ) -> Answer:
        if self._first_ms is None:
            self._first_ms = captured_ms
        self._forget(captured_ms)
        when = np.array([captured_ms - self._first_ms], np.float32)
        rows = np.flatnonzero(table[: self._room.rows, 0])
        memory = self._memory
        path, press, held, keys, values = self._step(
            when, table[rows], kinds(rows), own, memory.taken, *memory.parts
        )
        self._pictures.append((captured_ms, memory.write(keys, values)))
        return Answer(path, press, held)

    def _forget(self, now_ms: float) -> None:
        """Drop the earlier pictures that are too many or too old by now."""
        while self._pictures and (
            len(self._pictures) > self._room.pictures
            or now_ms - self._pictures[0][0] > self._room.longest_ms
        ):
            self._memory.taken[self._pictures.popleft()[1]] = False
