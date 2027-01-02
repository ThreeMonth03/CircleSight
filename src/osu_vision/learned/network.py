"""A player with a memory: a transformer over the notes of the last pictures.

Every note of every picture is a seat, and so is the player itself. Time and
place enter as rotations by real milliseconds and pixels, and turn the values
too: what a note said 400 ms ago arrives turned by those 400 ms.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from osu_vision.learned import journal, notes
from osu_vision.learned.answer import BINS, KNOTS

TASK = "player"
# Rotations at the start of a head: by time, across and down.
WAVES_MS = (24.0, 60.0, 150.0, 400.0, 1000.0, 2600.0, 7000.0, 20000.0)
WAVES_PX = (14.0, 40.0, 120.0, 400.0)
PER_HEAD = 2 * (len(WAVES_MS) + 2 * len(WAVES_PX))
WAVES_APPROACH = (0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56)
WAVES_PLACE_PX = (30.0, 80.0, 200.0, 600.0)
WAVES_LEFT_MS = (60.0, 150.0, 400.0, 1000.0)
NOTE_INPUTS = (
    notes.FACTS
    - notes.APPROACH
    + 2 * len(WAVES_APPROACH)
    + 2 * len(WAVES_LEFT_MS)
    + 4 * len(WAVES_PLACE_PX)
)
OWN_INPUTS = journal.FACTS + 2 * len(WAVES_MS) * (1 + journal.PRESSES)

Turns = tuple[Tensor, Tensor]
# Keys and values [H, seats, PER_HEAD], and which of these seats are taken.
Memory = tuple[Tensor, Tensor, Tensor]


@dataclass(frozen=True)
class PlayerShape:
    width: int = 192
    heads: int = 6
    depth: int = 4
    pictures: int = 160  # How many of them it remembers, unless they are
    longest_ms: float = 3400.0  # older: at few pictures per second.
    noted: int = 2  # The next presses that it tells.
    unsure: int = 0  # How many it is told of what may be a note.


def _waves(x: Tensor, lengths: tuple[float, ...]) -> Tensor:
    turn = x[..., None] * (2 * torch.pi / x.new_tensor(lengths))
    return torch.cat([turn.sin(), turn.cos()], -1)


def turns_at(times: Tensor, across: Tensor, down: Tensor) -> Turns:
    """The rotation that belongs to a time and place."""
    wide = times.new_tensor(WAVES_PX)
    turn = torch.cat(
        [
            times[..., None] / times.new_tensor(WAVES_MS),
            across[..., None] / wide,
            down[..., None] / wide,
        ],
        -1,
    )
    turn = (turn - turn.floor()) * 2 * torch.pi
    return turn.cos()[:, None], turn.sin()[:, None]


def _rotate(x: Tensor, turns: Turns, back: bool = False) -> Tensor:
    """Turn `x` [..., B, H, N, PER_HEAD] by turns [B, 1, N, PER_HEAD / 2]."""
    cos, sin = turns
    a, b = x.split(PER_HEAD // 2, -1)
    if back:
        return torch.cat([a * cos + b * sin, b * cos - a * sin], -1)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)


def _attend(query: Tensor, key: Tensor, value: Tensor, memory: Memory):
    """Look at the memory and at the present, without joining the two.

    The memory is large, and a copy of it takes longer than this.
    """
    keys, values, taken = memory
    before = query @ keys.transpose(-1, -2)
    before = before.masked_fill(~taken, -torch.inf)
    now = query @ key.transpose(-1, -2)
    weights = (torch.cat([before, now], -1) / PER_HEAD**0.5).softmax(-1)
    seats = keys.shape[1]
    return weights[..., :seats] @ values + weights[..., seats:] @ value


def _seated(taken: Tensor) -> tuple[Tensor, Tensor]:
    """The seats of each game that are taken, in order, then empty ones.

    As many for each game as the fullest has; and whether each is taken.
    """
    most = int(taken.sum(1).max())
    rows = taken.int().argsort(dim=1, descending=True, stable=True)[:, :most]
    return rows, taken.gather(1, rows)


def _pick(x: Tensor, rows: Tensor) -> Tensor:
    """These rows [B, N] of `x` [B, seats, width]."""
    return x.gather(1, rows[..., None].expand(-1, -1, x.shape[-1]))


class _RMSNorm(nn.Module):
    """As in PyTorch, whose own cannot be exported."""

    def __init__(self, width: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x: Tensor) -> Tensor:
        least = torch.finfo(x.dtype).eps
        return x * self.weight / (x.square().mean(-1, True) + least).sqrt()


class _Block(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = _RMSNorm(width), _RMSNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, width),
        )

    def _split(self, x: Tensor, turns: Turns) -> tuple[Tensor, ...]:
        """Query, key and value, each [B, H, N, PER_HEAD]."""
        joined = self.qkv(self.n1(x))
        parts = joined.unflatten(-1, (3, self.heads, PER_HEAD))
        turned = _rotate(parts.permute(2, 0, 3, 1, 4), turns)
        return turned.to(joined.dtype).unbind()

    def forward(
        self,
        x: Tensor,
        turns: Turns,
        mask: Tensor | None = None,
        memory: Memory | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Also returns the keys and values, for those who come later."""
        query, key, value = self._split(x, turns)
        if memory is None:
            found = F.scaled_dot_product_attention(
                query, key, value, attn_mask=mask
            )
        else:
            found = _attend(query, key, value, memory)
        found = _rotate(found, turns, back=True)
        x = x + self.out(found.transpose(1, 2).flatten(2))
        return x + self.mlp(self.n2(x)), key, value


class PlayerNetwork(nn.Module):
    def __init__(self, shape: PlayerShape | None = None):
        super().__init__()
        self.shape = shape = shape or PlayerShape()
        width = shape.width
        if width != shape.heads * PER_HEAD:
            raise ValueError(f"The width must be {PER_HEAD} for every head")
        self.note = self._reader(NOTE_INPUTS, width)
        self.own = self._reader(OWN_INPUTS, width)
        kinds = notes.KINDS if shape.unsure else notes.KINDS - 1
        self.kind = nn.Parameter(torch.randn(kinds, width) * 0.02)
        self.blocks = nn.ModuleList(
            _Block(width, shape.heads) for _ in range(shape.depth)
        )
        self.norm = _RMSNorm(width)
        self.path = nn.Linear(width, 2 * KNOTS)
        self.keys = nn.Linear(width, KNOTS)
        self.press = nn.Linear(width, shape.noted * BINS)
        nn.init.zeros_(self.path.weight)
        nn.init.zeros_(self.path.bias)

    @staticmethod
    def _reader(inputs: int, width: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(inputs, 2 * width),
            nn.GELU(),
            nn.Linear(2 * width, width),
        )

    def embed(self, table: Tensor, own: Tensor):
        """Seats [..., 1 + rows, width], whether taken, and their places.

        The player itself comes first.
        """
        table = table[..., : notes.CERTAIN + self.shape.unsure, :]
        kinds = notes.kinds(np.arange(table.shape[-2]))
        x = self.seats(table, torch.as_tensor(kinds, device=table.device), own)
        there = table[..., 0] > 0
        taken = torch.cat([torch.ones_like(there[..., :1]), there], -1)
        places = torch.cat(
            [own[..., None, journal.PLACE], table[..., notes.PLACE]], -2
        )
        return x, taken, places

    def seats(self, table: Tensor, kinds: Tensor, own: Tensor) -> Tensor:
        """The player itself, then the notes, each of its kind."""
        rows = self._notes(table) + self.kind[kinds]
        return torch.cat([self._own(own)[..., None, :], rows], -2)

    def _notes(self, table: Tensor) -> Tensor:
        approach = table[..., notes.APPROACH]
        left_ms = 1000 * table[..., notes.LEFT]
        known = (left_ms != 0)[..., None]
        return self.note(
            torch.cat(
                [
                    table[..., notes.APPROACH : notes.LEFT],
                    _waves(approach, WAVES_APPROACH),
                    _waves(left_ms, WAVES_LEFT_MS) * known,
                    _waves(table[..., 1], WAVES_PLACE_PX),
                    _waves(table[..., 2], WAVES_PLACE_PX),
                    table[..., notes.LEFT :],
                ],
                -1,
            )
        )

    def _own(self, own: Tensor) -> Tensor:
        presses = own[..., journal.FIRST_PRESS : journal.FLASHLIGHT].unflatten(
            -1, (journal.PRESSES, journal.PRESS_FACTS)
        )
        ago = presses[..., 0]
        units = presses.new_tensor([1 / journal.LONG_AGO_MS, 1, 1, 1])
        waited_ms = own[..., 0] * journal.UNIT
        return self.own(
            torch.cat(
                [
                    own[..., :1],
                    own[..., journal.PLACE] / 128 - 1,
                    own[..., journal.PLACE.stop : journal.FIRST_PRESS],
                    (presses * units).flatten(-2),
                    _waves(waited_ms, WAVES_MS),
                    _waves(ago, WAVES_MS).flatten(-2),
                    own[..., journal.FLASHLIGHT :],
                ],
                -1,
            )
        )

    def answer(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Path, presses and keys, from the seat of the player itself."""
        x = self.norm(x)
        path = self.path(x).unflatten(-1, (KNOTS, 2))
        press = self.press(x).unflatten(-1, (self.shape.noted, BINS))
        return path, press, self.keys(x)

    def forward(self, times: Tensor, table: Tensor, own: Tensor):
        """Whole games at once, every picture seeing only earlier ones.

        `times` [B, T] in ms count from the first picture of each game.
        """
        x, taken, places = self.embed(table, own)
        seats = x.shape[2]
        when = times[..., None].expand(-1, -1, seats).flatten(1)
        number = torch.arange(when.shape[1], device=x.device) // seats
        # Most seats are empty. Leave out as many as every game can spare.
        rows, there = _seated(taken.flatten(1))
        x, places = (_pick(part.flatten(1, 2), rows) for part in (x, places))
        when, number = when.gather(1, rows), number[rows]
        turns = turns_at(when, places[..., 0], places[..., 1])
        mask = (number[:, None] <= number[:, :, None]) & there[:, None]
        mask = mask & (
            when[:, :, None] - when[:, None] <= self.shape.longest_ms
        )
        mask = mask | torch.eye(
            rows.shape[1], dtype=torch.bool, device=x.device
        )
        for block in self.blocks:
            x, _, _ = block(x, turns, mask[:, None])
        # The player is the first of every picture, and always there.
        own_rows = torch.arange(times.shape[1], device=x.device) * seats
        first = torch.searchsorted(
            rows.masked_fill(~there, when.shape[1] * seats),
            own_rows.expand(len(rows), -1).contiguous(),
        )
        return self.answer(_pick(x, first))


class Step(nn.Module):
    """One picture of one game, with the memory handed in and out.

    Only seats that are taken take part, here and in the memory. Nobody looks
    at the others, and they would be nine of ten.
    """

    def __init__(self, network: PlayerNetwork):
        super().__init__()
        self.network = network

    def forward(self, when, table, kinds, own, taken, *memory):
        """The memory: the keys of every block, then the values of each."""
        x = self.network.seats(table, kinds, own)[None]
        places = torch.cat([own[None, journal.PLACE], table[:, notes.PLACE]])
        across, down = places[None, :, 0], places[None, :, 1]
        turns = turns_at(when.expand(1, x.shape[1]), across, down)
        new_keys, new_values = [], []
        for number, block in enumerate(self.network.blocks):
            keys = memory[number]
            values = memory[number + len(self.network.blocks)]
            x, key, value = block(x, turns, memory=(keys, values, taken))
            new_keys.append(key[0])
            new_values.append(value[0])
        path, press, held = self.network.answer(x[0, 0])
        return (
            *(path, press, held),
            *(torch.stack(new_keys), torch.stack(new_values)),
        )


def save_player(path, network: PlayerNetwork) -> None:
    facts = {"task": TASK, "shape": asdict(network.shape)}
    torch.save({"model": network.state_dict(), **facts}, path)


# The place among the inputs of a note that was empty in older players.
_ONCE_EMPTY = notes.LEFT - notes.APPROACH + 2 * len(WAVES_APPROACH)


def _widened(weights: dict[str, Tensor]) -> dict[str, Tensor]:
    """A player ignores what notes did not tell yet when it was trained."""
    for name, inputs in (("note", NOTE_INPUTS), ("own", OWN_INPUTS)):
        weight = weights[f"{name}.0.weight"]
        missing = inputs - weight.shape[1]
        if missing > notes.FACTS - notes.DOTS.start and name == "note":
            empty = slice(_ONCE_EMPTY, _ONCE_EMPTY + 2 * len(WAVES_LEFT_MS))
            weight[:, empty] = 0
        weights[f"{name}.0.weight"] = F.pad(weight, (0, missing))
    return weights


def taught_more(
    network: PlayerNetwork, noted: int, unsure: int
) -> PlayerNetwork:
    """The same player, but it tells more presses and is told more notes.

    Presses that it never told begin like the last one that it did. Of what
    may be a note it thinks at first as of any other note.
    """
    before = network.shape.noted
    taught = PlayerNetwork(replace(network.shape, noted=noted, unsure=unsure))
    weights = dict(network.state_dict())
    for name in ("press.weight", "press.bias"):
        rows = weights[name].unflatten(0, (before, BINS))
        chosen = [min(row, before - 1) for row in range(noted)]
        weights[name] = rows[chosen].flatten(0, 1)
    if unsure and len(weights["kind"]) == notes.KINDS - 1:
        kind = weights["kind"]
        weights["kind"] = torch.cat([kind, kind[:1]])
    taught.load_state_dict(weights)
    return taught


def load_player(path, device) -> PlayerNetwork:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("task") != TASK:
        raise ValueError(f"{path} is not a {TASK} checkpoint")
    network = PlayerNetwork(PlayerShape(**checkpoint["shape"])).to(device)
    network.load_state_dict(_widened(checkpoint["model"]))
    return network.eval()
