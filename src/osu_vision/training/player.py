"""Train the player: it imitates the teacher, in rounds.

In the first round the teacher plays. Then the player does most of the games
itself, and the teacher corrects it at every picture. All lessons are kept, so
nothing that was learned is forgotten.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

from osu_vision.datasets.library import EXAM, TRAINING, entries
from osu_vision.frame import HEIGHT, WIDTH
from osu_vision.learned import journal, notes
from osu_vision.learned.answer import (
    BIN_MS,
    BINS,
    KNOT_MS,
    KNOTS,
    LENGTH_MS,
    PATH_UNIT_PX,
)
from osu_vision.learned.network import (
    PlayerNetwork,
    PlayerShape,
    load_player,
    save_player,
)
from osu_vision.paths import CHECKPOINTS, LESSONS
from osu_vision.simulation.shared_eyes import SharedEyes
from osu_vision.training import checkpoint
from osu_vision.training.lessons import Arrays, Job, make_all, sit_down
from osu_vision.training.loop import (
    Batch,
    Learner,
    Pace,
    Recipe,
    StopRequest,
    batch_of,
    checkpoint_path,
    resume,
    run,
)
from osu_vision.workers import worker_pool

# Training seeds stay below those of the exam and of held out lessons.
TRAINING_SEED, HELD_OUT_SEED = 777, 778
PICTURES_PER_FILE = 2_500
HIDDEN_SHARE = 0.3  # A game with more hidden notes counts as one with HD.
PRESS_SPREAD_BINS = 0.8
SOON_MS = 60.0  # Presses this soon after the plan begins are examined.
RIGHT_MS = 12.0
# Path, next press, the one after, keys, and presses beside the note.
WEIGHTS = 0.3, 1.0, 0.3, 0.5, 2.0
INSIDE = 0.4  # Of the radius: closer to the middle is no better.
FAR_BESIDE = 4.0  # Radii. Farther off is no worse.


@dataclass(frozen=True)
class Settings:
    rounds: int = 16
    first_pictures: int = 1_000_000
    round_pictures: int = 250_000
    held_out_pictures: int = 30_000
    player_share: float = 0.85  # Of the games, once it can play.
    chunks: int = 40  # Per round.
    batches: int = 50  # Per chunk.
    games: int = 10  # Per batch,
    pictures: int = 160  # each with so many pictures in a row.
    hidden_weight: float = 1.6  # How much more often HD games are read.
    learning_rate: float = 1e-3
    start_from: str = ""  # A trained player to improve, or a fresh start.
    workers: int = 24
    device: str = "cuda"
    shape: PlayerShape = field(default_factory=PlayerShape)

    @property
    def all_chunks(self) -> int:
        return self.rounds * self.chunks


class Lessons:
    """All files of lessons, in memory."""

    def __init__(self, hidden_weight: float = 1.0):
        self._hidden_weight = hidden_weight
        self._files: list[Arrays] = []
        self._games: list[tuple[int, int, int]] = []  # File, first, length.
        self._weights: list[float] = []

    def add(self, path: Path) -> None:
        with np.load(path) as stored:
            arrays = {name: stored[name] for name in stored.files}
        first = 0
        for length in arrays.pop("length").tolist():
            heads = arrays["table"][first : first + length, : notes.HEADS]
            there = heads[..., 0] > 0
            hidden = (heads[..., notes.HIDDEN] * there).sum()
            often = hidden > HIDDEN_SHARE * max(1, there.sum())
            self._games.append((len(self._files), first, length))
            self._weights.append(self._hidden_weight if often else 1.0)
            first += length
        self._files.append(arrays)

    @property
    def pictures(self) -> int:
        return sum(length for _, _, length in self._games)

    def draw(
        self, rng: np.random.Generator, games: int, pictures: int
    ) -> Arrays:
        """Parts of random games; longer games are read more often."""
        lengths = np.array([length for _, _, length in self._games])
        chances = np.maximum(lengths - pictures, 0) * self._weights
        if not chances.sum():
            raise ValueError("No game is long enough")
        parts = []
        for index in rng.choice(
            len(lengths), games, p=chances / chances.sum()
        ):
            file, first, length = self._games[index]
            first += int(rng.integers(0, length - pictures + 1))
            rows = slice(first, first + pictures)
            part = {k: v[rows].copy() for k, v in self._files[file].items()}
            for axis in (0, 1):
                if rng.random() < 0.5:
                    mirror(part, axis)
            parts.append(part)
        arrays = {
            name: np.stack([p[name] for p in parts]) for name in parts[0]
        }
        when = arrays["when"]
        arrays["when"] = (when - when[:, :1]).astype(np.float32)
        return arrays


def mirror(part: Arrays, axis: int) -> None:
    """Turn a game around, across (0) or down (1)."""
    farthest = (WIDTH - 1, HEIGHT - 1)[axis]
    table, own = part["table"], part["own"]
    for rows, place in ((table, notes.PLACE), (own, journal.PLACE)):
        column = place.start + axis
        rows[..., column] = farthest - rows[..., column]
    ways = notes.WAY_POINTS
    table[..., ways.start + axis : ways.stop : 2] *= -1
    own[..., journal.VELOCITY.start + axis] *= -1
    own[..., journal.BACK.start + axis : journal.BACK.stop : 2] *= -1
    off = journal.FIRST_PRESS + 1 + axis
    own[..., off : journal.FACTS - 1 : journal.PRESS_FACTS] *= -1
    part["path"][..., axis] *= -1


def player_loss(answer, own, path, press, keys) -> torch.Tensor:
    """How far the answer is from what the teacher showed."""
    told_path, told_press, told_keys = (part.float() for part in answer)
    # What comes soon is what is carried out, before the next plan is there.
    nearer = torch.linspace(1.5, 0.5, KNOTS, device=path.device)
    off = functional.smooth_l1_loss(
        told_path * PATH_UNIT_PX, path, beta=1.0, reduction="none"
    )
    odds = told_press.log_softmax(-1)
    surprise = -(press_chances(press) * odds).sum(-1).flatten(0, -2).mean(0)
    held = functional.binary_cross_entropy_with_logits(told_keys, keys)
    aside = beside(told_path * PATH_UNIT_PX, odds[..., 0, :], own, path, press)
    way = (off.sum(-1) * nearer).mean()
    parts = way, surprise[0], surprise[1], held, aside
    return torch.stack(parts) @ off.new_tensor(WEIGHTS)


def beside(told_path, odds, own, path, press) -> torch.Tensor:
    """How far from the note the next press will be, in radii.

    The way and the press can each be nearly right and still miss together,
    when the key goes down just before the cursor is there. So this asks for
    both at once: where will the cursor be when the key probably goes down?
    """
    waited = own[..., journal.WAITED, None] * journal.UNIT
    radius = own[..., journal.RADIUS, None] * journal.RADIUS_UNIT_PX
    due = press[..., :1] - waited
    known = (press[..., :1] >= 0) & (due >= 0) & (due < LENGTH_MS)
    note = place_at(path, due)
    bins = torch.arange(BINS - 1, device=path.device)
    times = bins * BIN_MS - waited
    planned = (times >= 0) & (times < LENGTH_MS)
    off = (place_at(told_path, times) - note).square().sum(-1)
    radii = off.clamp_min(1e-6).sqrt() / radius
    aside = (radii - INSIDE).clamp(0, FAR_BESIDE)
    cost = (odds[..., :-1].exp() * planned * aside).sum(-1, keepdim=True)
    return (cost * known).sum() / known.sum().clamp_min(1)


def place_at(way: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
    """Where a way of knots is at these ms: [..., KNOTS, 2] at [..., N]."""
    knots = functional.pad(way, (0, 0, 1, 0))  # It begins at the cursor.
    at = (times / KNOT_MS).clamp(0, KNOTS)
    first = at.floor().clamp_max(KNOTS - 1)
    index = first.long()[..., None].expand(*times.shape, 2)
    before, after = knots.gather(-2, index), knots.gather(-2, index + 1)
    return before + (after - before) * (at - first)[..., None]


def press_chances(press: torch.Tensor) -> torch.Tensor:
    """A small hill around each time in ms, or all in the last bin."""
    bins = torch.arange(BINS, device=press.device)
    away = (bins - press[..., None] / BIN_MS) / PRESS_SPREAD_BINS
    hill = torch.exp(-0.5 * away**2)
    later = (bins == BINS - 1).float()
    chances = torch.where(press[..., None] < 0, later, hill * (1 - later))
    return chances / chances.sum(-1, keepdim=True).clamp_min(1e-6)


def judge(answer, own, path, press) -> dict[str, float]:
    """In words: how good the presses are that come next, and the path."""
    told_path, told_press, _ = (part.float() for part in answer)
    waited_ms = own[..., journal.WAITED] * journal.UNIT
    chances, first = told_press[..., 0, :].softmax(-1), press[..., 0]
    soon = (first >= 0) & (first - waited_ms < SOON_MS)
    calm = (first < 0) | (first - waited_ms > SOON_MS + 40)
    times = torch.arange(BINS - 1, device=press.device) * BIN_MS
    error = (chances[..., :-1].argmax(-1) * BIN_MS - first)[soon].abs()
    early = times < (waited_ms + SOON_MS)[..., None]
    invented = (chances[..., :-1] * early).sum(-1)[calm] > 0.5
    off = (told_path * PATH_UNIT_PX - path).norm(dim=-1)[..., KNOTS // 2 - 1]
    return {
        "press_right": (error < RIGHT_MS).float().mean().item(),
        "press_missed": (chances[..., -1][soon] > 0.5).float().mean().item(),
        "press_invented": invented.float().mean().item(),
        "path_px": off.median().item(),
        "press_beside": beside(
            told_path * PATH_UNIT_PX,
            told_press[..., 0, :].log_softmax(-1),
            own,
            path,
            press,
        ).item(),
    }


class Trainer(Learner):
    """The learner of the player."""

    def __init__(self, settings: Settings):
        torch.manual_seed(7)
        self.chosen = settings
        model = PlayerNetwork(settings.shape).to(settings.device)
        if settings.start_from:
            known = load_player(settings.start_from, settings.device)
            model.load_state_dict(known.state_dict())
        kept = asdict(settings)
        for name in ("workers", "device"):
            del kept[name]
        recipe = Recipe(
            settings.all_chunks * settings.batches,
            settings.learning_rate,
            weight_decay=0.02,
            betas=(0.9, 0.98),
            longest_step=1.0,
            averaged=0.999,
        )
        super().__init__(model, recipe, kept)

    def error(self, batch: Batch, noise: torch.Generator) -> torch.Tensor:
        when, table, own, path, press, keys = batch
        with self.half_precision():
            answer = self.model(when, table, own)
        return player_loss(answer, own, path, press, keys)

    def trained(self) -> PlayerNetwork:
        network = PlayerNetwork(self.chosen.shape)
        network.load_state_dict(self.average.module.state_dict())
        return network

    def examine(self, batches: list[Batch]) -> dict:
        """On games that training never sees."""
        self.average.eval()
        losses, found = [], []
        for batch in batches:
            when, table, own, path, press, keys = self.on_device(batch)
            with torch.no_grad(), self.half_precision():
                answer = self.average(when, table, own)
            losses.append(player_loss(answer, own, path, press, keys).item())
            found.append(judge(answer, own, path, press))
        means = {k: np.mean([one[k] for one in found]) for k in found[0]}
        entry = {"held_out": float(np.mean(losses)), **means}
        return {name: round(float(value), 4) for name, value in entry.items()}


def batches_from(
    lessons: Lessons, settings: Settings, seed: tuple[int, ...]
) -> list[Batch]:
    """One chunk; its number seeds everything random."""
    rng = np.random.default_rng(seed)
    chunk = []
    for _ in range(settings.batches):
        drawn = lessons.draw(rng, settings.games, settings.pictures)
        names = "when", "table", "own", "path", "press", "keys"
        chunk.append(batch_of(*(drawn[name] for name in names)))
    return chunk


class Course:
    """The files of one run: its lessons, and the player of each round."""

    def __init__(self, output: Path, settings: Settings):
        self.name, self.settings = output.stem, settings
        self.lessons = LESSONS / self.name
        # The player as it was when the round began.
        self.playing = CHECKPOINTS / f"{self.name}.playing.pt"

    def held_out(self) -> list[Job]:
        count = self.settings.held_out_pictures
        return self._jobs("held_out", EXAM, (HELD_OUT_SEED,), count)

    def round(self, number: int) -> list[Job]:
        """The lessons of a round, most of them played by the player."""
        settings, seed = self.settings, (TRAINING_SEED, number)
        folder = f"round_{number:02d}"
        if number == 0 and not settings.start_from:
            count = settings.first_pictures
            return self._jobs(folder, TRAINING, seed, count)
        jobs = self._jobs(folder, TRAINING, seed, settings.round_pictures)
        share = settings.player_share
        return [
            replace(job, player=self.playing, player_share=share)
            for job in jobs
        ]

    def _jobs(self, folder: str, part: str, seed, pictures: int) -> list[Job]:
        files = -(-pictures // PICTURES_PER_FILE)
        return [
            Job(
                self.lessons / folder / f"{number:04d}.npz",
                part,
                (*seed, number),
                PICTURES_PER_FILE,
            )
            for number in range(files)
        ]


def _study(trainer: Trainer, course: Course, pool, stopped, save) -> bool:
    """All rounds that are left; False when asked to stop."""
    settings = course.settings
    unseen, known = Lessons(), Lessons(settings.hidden_weight)
    jobs = course.held_out()
    if not make_all(pool, jobs, stopped):
        return False
    for job in jobs:
        unseen.add(job.output)
    held = batches_from(unseen, settings, (HELD_OUT_SEED,))[:10]
    for number in range(settings.rounds):
        until = (number + 1) * settings.chunks
        jobs = course.round(number)
        if trainer.done == until - settings.chunks:
            save_player(course.playing, trainer.trained())
            if not make_all(pool, jobs, stopped):
                return False
        for job in jobs:
            known.add(job.output)
        if trainer.done >= until:
            continue
        print(f"Round {number}: {known.pictures} pictures", flush=True)
        chunks = _chunks(known, trainer, until)
        pace = Pace(until, report_every=10)
        if not run(
            trainer, chunks, lambda: trainer.examine(held), pace, save, stopped
        ):
            return False
        save()
    return True


def _chunks(
    lessons: Lessons, trainer: Trainer, until: int
) -> Iterator[list[Batch]]:
    for number in range(trainer.done, until):
        yield batches_from(lessons, trainer.chosen, (TRAINING_SEED, 0, number))


def train(
    output: Path, detector: Path, rings: Path, settings: Settings
) -> bool:
    """Train, or continue the interrupted run of the same name."""
    path, stop = checkpoint_path(output), StopRequest()
    path.parent.mkdir(parents=True, exist_ok=True)
    trainer, course = Trainer(settings), Course(output, settings)
    resume(trainer, path, settings.all_chunks)
    device, workers = settings.device, settings.workers
    with (
        SharedEyes(detector, rings, device, workers) as shared,
        worker_pool(workers, sit_down, shared.invitation) as pool,
    ):
        finished = _study(
            trainer,
            course,
            pool,
            lambda: stop.asked,
            lambda: checkpoint.save(path, trainer.state()),
        )
        if not finished:
            pool.shutdown(cancel_futures=True)
            print(f"Stopped at chunk {trainer.done}; run again to continue")
            return False
    save_player(output, trainer.trained())
    report = {
        "kind": "imitation_of_a_teacher_in_simulated_games",
        "settings": trainer.settings,
        "seen_through": [detector.name, rings.name],
        "training_charts": [entry.map for entry in entries(TRAINING)],
        "history": trainer.history,
        "elapsed_s": trainer.elapsed_s,
        "limits": "Offline training; no gameplay demonstrated.",
    }
    text = json.dumps(report, indent=2)
    output.with_suffix(".training.json").write_text(text)
    checkpoint.remove(path)
    course.playing.unlink(missing_ok=True)
    return True
