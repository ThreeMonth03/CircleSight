"""One graphics card that looks at many games at once.

Games run in processes of their own, and each asks about one picture at a
time. If each had its own networks, the card would spend its time switching.
Here a thread of the main process answers all of them in batches. Pictures and
answers lie in shared memory; what is sent only tells that they are there.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass
from multiprocessing import get_context
from multiprocessing.connection import wait
from multiprocessing.queues import SimpleQueue
from typing import Protocol

import numpy as np
import torch

from osu_vision.frame import CHANNELS, HEIGHT, HISTORY_LAGS_MS, WIDTH
from osu_vision.perception.detector import load_detector
from osu_vision.perception.perception import Eyes
from osu_vision.perception.ring_network import LINES, load_rings
from osu_vision.perception.rings import ANGLES, RADII

SPAWN = get_context("spawn")
MOST_AT_ONCE = 48  # Games per batch.
MOST_SPOTS = 32  # Unrolled pictures per question; the rest is asked after.
# A card that stopped hangs up, and every game notices at once. One that is
# only slow, because other programs use it too, may take many waits of a
# second. They are counted, because time also goes by during a pause.
PATIENCE, WAIT_S = 1800, 1.0
IDLE_S = 0.02
DEPTH = 3 * len(HISTORY_LAGS_MS)
# What a game asks: find the notes, or read their rings.
LOOK, READ = b"look", b"read"
DONE = b"done"


class Line(Protocol):
    """One end of a pipe."""

    def send_bytes(self, _data: bytes, /) -> None: ...

    def recv_bytes(self) -> bytes: ...

    def poll(self, _wait_s: float, /) -> bool: ...


class _Shared:
    """An array with one entry per seat, in memory of all processes."""

    def __init__(self, shape: tuple[int, ...], kind: type):
        self._shape, self._kind = shape, kind
        size = int(np.prod(shape)) * np.dtype(kind).itemsize
        self._memory = SPAWN.RawArray("b", size)

    def view(self) -> np.ndarray:
        return np.frombuffer(self._memory, self._kind).reshape(self._shape)


@dataclass(frozen=True)
class Invitation:
    """All that a process needs to take a seat. Goes to it when it starts."""

    seats: SimpleQueue[int]  # The free ones.
    cards: Sequence[Line]  # The line to the card, one per seat.
    pictures: _Shared
    maps: _Shared
    spots: _Shared
    counts: _Shared
    lines: _Shared
    lags_ms: tuple[float, ...]
    approach_bias: np.ndarray
    faded_bias: np.ndarray | None  # None without a ring reader.


class _Asking:
    def __init__(self, invitation: Invitation, seat: int):
        self._card = invitation.cards[seat]

    def _ask(self, what: bytes) -> None:
        try:
            self._card.send_bytes(what)
            for _ in range(PATIENCE):
                if self._card.poll(WAIT_S):
                    self._card.recv_bytes()
                    return
        except (EOFError, ConnectionError) as error:
            raise ConnectionError(
                "The shared graphics card stopped"
            ) from error
        raise TimeoutError("The shared graphics card gave no answer")


class _Finder(_Asking):
    """The detector, as a game sees it."""

    def __init__(self, invitation: Invitation, seat: int):
        super().__init__(invitation, seat)
        self.lags_ms = invitation.lags_ms
        self.approach_bias = invitation.approach_bias
        self._picture = invitation.pictures.view()[seat]
        self._maps = invitation.maps.view()[seat]

    def __call__(self, pixels: np.ndarray) -> np.ndarray:
        self._picture[:] = pixels
        self._ask(LOOK)
        return self._maps.copy()


class _Reader(_Asking):
    """The ring reader, as a game sees it."""

    def __init__(self, invitation: Invitation, seat: int, bias: np.ndarray):
        super().__init__(invitation, seat)
        self.faded_bias = bias
        self._spots = invitation.spots.view()[seat]
        self._count = invitation.counts.view()[seat]
        self._lines = invitation.lines.view()[seat]

    def __call__(self, pictures: np.ndarray) -> np.ndarray:
        parts = []
        for first in range(0, len(pictures), MOST_SPOTS):
            part = pictures[first : first + MOST_SPOTS]
            self._spots[: len(part)] = part
            self._count[0] = len(part)
            self._ask(READ)
            parts.append(self._lines[: len(part)].copy())
        return np.concatenate(parts)


def take_seat(invitation: Invitation) -> Eyes:
    """The networks for one game; the process keeps its seat to the end."""
    seat = invitation.seats.get()
    bias = invitation.faded_bias
    reader = None if bias is None else _Reader(invitation, seat, bias)
    return Eyes(_Finder(invitation, seat), reader)


class SharedEyes:
    """Answers all seats while it is open."""

    def __init__(self, detector, rings, device, seats: int):
        self._device = device
        self._detector = load_detector(detector, device)
        self._rings = load_rings(rings, device) if rings else None
        pairs = [SPAWN.Pipe() for _ in range(seats)]
        self._games = [ours for ours, _ in pairs]
        self.invitation = Invitation(
            seats=SPAWN.SimpleQueue(),
            cards=[theirs for _, theirs in pairs],
            pictures=_Shared((seats, HEIGHT, WIDTH, DEPTH), np.uint8),
            maps=_Shared(
                (seats, CHANNELS, HEIGHT // 2, WIDTH // 2), np.float32
            ),
            spots=_Shared((seats, MOST_SPOTS, ANGLES, RADII, DEPTH), np.uint8),
            counts=_Shared((seats, 1), np.int32),
            lines=_Shared((seats, MOST_SPOTS, LINES, RADII), np.float32),
            lags_ms=self._detector.shape.lags_ms,
            approach_bias=self._detector.approach_bias.cpu().numpy(),
            faded_bias=self._rings and self._rings.faded_bias.cpu().numpy(),
        )
        for seat in range(seats):
            self.invitation.seats.put(seat)
        self._closing = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def __enter__(self) -> SharedEyes:
        self._thread.start()
        return self

    def __exit__(self, *_) -> None:
        self._closing.set()
        self._thread.join()

    def _serve(self) -> None:
        """Answer until closed. After an error too, no game waits in vain."""
        try:
            self._answer()
        finally:
            for game in self._games:
                game.close()

    def _answer(self) -> None:
        waiting: dict[bytes, list[int]] = {LOOK: [], READ: []}
        answer = {LOOK: self._look, READ: self._read}
        while not self._closing.is_set():
            self._gather(waiting)
            what = max(waiting, key=lambda kind: len(waiting[kind]))
            seats = waiting[what][:MOST_AT_ONCE]
            if not seats:
                continue
            del waiting[what][:MOST_AT_ONCE]
            answer[what](seats)
            for seat in seats:
                self._games[seat].send_bytes(DONE)

    def _gather(self, waiting: dict[bytes, list[int]]) -> None:
        """Take in every question, but wait only if there is nothing to do."""
        asking = wait(self._games, 0.0 if any(waiting.values()) else IDLE_S)
        for seat, game in enumerate(self._games):
            if game in asking:
                waiting[game.recv_bytes()].append(seat)

    def _run(self, model: torch.nn.Module, pictures: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(pictures).to(self._device).permute(0, 3, 1, 2)
        with torch.inference_mode():
            return model(x.float() / 255).cpu().numpy()

    def _look(self, seats: list[int]) -> None:
        pictures = self.invitation.pictures.view()[seats]
        maps = self.invitation.maps.view()
        maps[seats] = self._run(self._detector, pictures)

    def _read(self, seats: list[int]) -> None:
        assert self._rings is not None
        invitation = self.invitation
        counts = invitation.counts.view()[seats, 0]
        shown = np.arange(MOST_SPOTS) < counts[:, None]
        rows, columns = np.nonzero(shown)
        seats_of = np.asarray(seats)[rows]
        spots = invitation.spots.view()[seats_of, columns]
        invitation.lines.view()[seats_of, columns] = self._run(
            self._rings, spots
        )
