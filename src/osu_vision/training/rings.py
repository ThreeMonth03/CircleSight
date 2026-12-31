"""Train the network that tells the notes on one spot apart.

It learns from the clips and the recordings that the detector learns from,
unrolled by the very code that live play uses. The same parts are held out.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

from osu_vision.datasets.clips import covered_clips
from osu_vision.datasets.labels import STRIDE
from osu_vision.datasets.library import EXAM, TRAINING
from osu_vision.frame import (
    APPROACH,
    HEAD,
    HIDDEN,
    OFFSET_X,
    OFFSET_Y,
    SIZE,
    SIZE_UNIT_PX,
    ring_radius,
)
from osu_vision.perception.detector import Shape
from osu_vision.perception.ring_network import (
    LINES,
    RingNetwork,
    TorchRings,
    load_rings,
    save_rings,
)
from osu_vision.perception.rings import (
    ANGLES,
    EDGE,
    FADED_SEEN,
    FADES,
    RADII,
    RINGS,
    SAME_FADED,
    SAME_RING,
    bin_at,
    faded_approach,
    faded_radius,
    listed_in_both,
    unroll,
)
from osu_vision.training import checkpoint
from osu_vision.training.calibration import bias_of
from osu_vision.training.detector import (
    HELD_OUT_CHUNKS,
    HELD_OUT_SEED,
    Arrays,
    arrays_of,
    calibration_jobs,
    distract,
    real_frames,
    render_chunk,
    write_report,
)
from osu_vision.training.loop import (
    Batch,
    Pace,
    PictureLearner,
    Recipe,
    StopRequest,
    batch_of,
    checkpoint_path,
    in_order,
    resume,
    run,
)
from osu_vision.workers import worker_pool

# Notes of a stack lie a tenth of a radius apart. A ring counts as centred
# here up to the first distance, and as another note's from the second on.
HERE, ELSEWHERE = (0.15, 1.5), (0.28, 3.0)  # In radii, but at least pixels.
FAINT = 0.92  # An approach from which on a ring is too faint to demand.
LINE_WIDTH, FADED_WIDTH = 0.9, 2.0  # Of the target, in bins.
# Lines closer than this many widths touch, and take turns in two answers.
TOUCHING = 6.0
EMPTY = float(np.exp(-((TOUCHING / 2) ** 2) / 2))  # Of a line, where it ends.
# A ring read this many bins off still counts as found, and with HD.
CLOSE, FADED_CLOSE = 2.0, 4.0
SAME_NOTE = 0.12  # Readings further off are of another note.
# How far off the detector is: mostly little, at times more, and in size.
AIM_ERRORS_PX, POOR_SHARE, SIZE_ERROR = (1.2, 0.3), 0.25, 0.04
BESIDE_SHARE, BESIDE_PX = 0.35, (2.5, 14.0)  # Places next to a note.
COVERED = 4  # One clip in so many shows a note that comes up on a slider.
REAL_PASSES = 2  # Each with other cursors and places.
_BINS = np.arange(RADII)


@dataclass(frozen=True)
class Settings:
    chunks: int = 8000
    chunk: int = 256  # Clips drawn together by one worker.
    batches: int = 3  # Per chunk; the number of notes varies.
    real_per_chunk: int = 240  # Recorded notes.
    workers: int = 18
    learning_rate: float = 3e-3
    start_from: str = ""  # A trained network to improve, or a fresh start.
    device: str = "cuda"


@dataclass(frozen=True)
class Note:
    x: float
    y: float
    approach: float
    radius: float
    hidden: bool = False  # Without a ring, as with HD.


def notes_of(target: np.ndarray) -> list[Note]:
    """The labelled notes, from the maps that the detector learns.

    Without those with HD of which only the slider body is left.
    """
    notes = []
    for row, column in np.argwhere(target[HEAD] == 1):
        cell = target[:, row, column].astype(np.float64)
        x, y = column + cell[OFFSET_X], row + cell[OFFSET_Y]
        radius = cell[SIZE] * SIZE_UNIT_PX
        place = x * STRIDE, y * STRIDE
        note = Note(*place, cell[APPROACH], radius, cell[HIDDEN] > 0)
        if not (note.hidden and note.approach < FADED_SEEN[0]):
            notes.append(note)
    return notes


def _line(place: float, width: float = LINE_WIDTH) -> np.ndarray:
    return np.exp(-((_BINS - place) ** 2) / (2 * width**2))


def _stands(
    note: Note, assumed: float
) -> tuple[tuple[int, int], float, float]:
    """The two answers a note may be in, the bin of its line, its width."""
    if note.hidden:
        return FADES, bin_at(faded_radius(note.approach)), FADED_WIDTH
    size = note.radius / assumed
    return RINGS, bin_at(size * ring_radius(note.approach)), LINE_WIDTH


def _faint_near(place, judged: np.ndarray) -> bool:
    """Whether an object here is too faint to have a label.

    `judged` is the weight of the detector's heads. It is 0 around those, but
    not in the cells next to a clear note, so it takes a look further out.
    """
    column, row = (int(value // STRIDE) for value in place)
    rows = slice(max(0, row - 2), row + 3)
    return bool((judged[rows, max(0, column - 2) : column + 3] == 0).any())


def _draw(wanted: np.ndarray, lines: list[tuple[float, float]]) -> None:
    """Lines as (bin, width) in two answers, so that no neighbours touch."""
    turn, last = 0, -np.inf
    for spot, width in sorted(lines):
        turn = 1 - turn if spot - last < TOUCHING * width else 0
        last = spot
        np.maximum(wanted[turn], _line(spot, width), out=wanted[turn])


def answer(
    place, notes: list[Note], assumed: float, faint: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """The lines around a place, and where in the picture they count.

    `assumed` is the note radius that the picture was unrolled with. It is
    never quite right, and the lines stand where that puts them.
    """
    wanted = np.zeros((LINES, RADII), np.float32)
    weight = np.ones((LINES, RADII), np.float32)
    weight[EDGE] = 0
    if faint:  # Then nothing is known about the approaches of faint notes.
        first, last = (bin_at(faded_radius(a)) for a in FADED_SEEN)
        beyond = (first > _BINS) | (last < _BINS)
        weight[np.ix_(FADES, beyond)] = 0
    here: dict[tuple[int, int], list[tuple[float, float]]] = {
        RINGS: [],
        FADES: [],
    }
    for note in notes:
        away = np.hypot(note.x - place[0], note.y - place[1])
        near, elsewhere = (
            max(share * note.radius, pixels)
            for share, pixels in (HERE, ELSEWHERE)
        )
        if away > elsewhere:
            continue
        kinds, spot, width = _stands(note, assumed)
        if away > near or note.approach > FAINT:
            weight[np.ix_(kinds, np.abs(_BINS - spot) < 3 * width)] = 0
        else:
            here[kinds].append((spot, width))
            wanted[EDGE] = _line(bin_at(note.radius / assumed))
            weight[EDGE] = 1
    for kinds, lines in here.items():
        both = wanted[list(kinds)]
        _draw(both, lines)
        wanted[list(kinds)] = both
    weight[wanted > 0.05] = 1
    return wanted, weight


def places_of(notes: list[Note], rng: np.random.Generator) -> np.ndarray:
    """Where the detector would ask, and some places where no note is."""
    centres = np.array([(note.x, note.y) for note in notes])
    error = np.where(rng.random(len(centres)) < POOR_SHARE, *AIM_ERRORS_PX)
    asked = centres + rng.normal(0, 1, centres.shape) * error[:, None]
    beside = centres[rng.random(len(centres)) < BESIDE_SHARE]
    turn = rng.uniform(0, 2 * np.pi, len(beside))
    away = rng.uniform(*BESIDE_PX, len(beside))
    direction = np.column_stack([np.cos(turn), np.sin(turn)])
    return np.concatenate([asked, beside + away[:, None] * direction])


def examples(pixels, targets, judged, rng: np.random.Generator) -> Arrays:
    """Unrolled pictures, wanted answers and weights for some clips.

    The clips come with the targets and weights that the detector learns from.
    """
    # In a break there may be no note in any of them.
    pictures = [np.empty((0, ANGLES, RADII, pixels.shape[3]), np.uint8)]
    wanted, weights = [], []
    for clip, target, seen in zip(pixels, targets, judged, strict=True):
        notes = notes_of(target)
        if not notes:
            continue
        places = places_of(notes, rng)
        error = np.clip(rng.normal(0, SIZE_ERROR), -0.12, 0.12)
        assumed = notes[0].radius * (1 + error)
        pictures.append(unroll(clip, places, assumed))
        for place in places:
            faint = _faint_near(place, seen[HEAD])
            truth, weight = answer(place, notes, assumed, faint)
            wanted.append(truth)
            weights.append(weight)
    count = len(wanted), LINES, RADII
    return (
        np.concatenate(pictures),
        np.array(wanted, np.float32).reshape(count),
        np.array(weights, np.float32).reshape(count),
    )


def render_examples(job: tuple[str, int, int]) -> Arrays:
    part, count, seed = job
    rng, covered = np.random.default_rng((11, seed)), count // COVERED
    usual = examples(*render_chunk((part, count - covered, seed)), rng)
    clips = covered_clips(covered, np.random.default_rng((13, seed)))
    extra = examples(*arrays_of(clips, covered), rng)
    pictures, wanted, weights = map(
        np.concatenate, zip(usual, extra, strict=True)
    )
    return pictures, wanted, weights


def faded_notes(job: tuple[str, int, int]) -> tuple[np.ndarray, np.ndarray]:
    """The notes with HD of some clips, unrolled, and their approaches."""
    pixels, target, _ = render_chunk(job)
    pictures = [np.empty((0, ANGLES, RADII, pixels.shape[3]), np.uint8)]
    truth: list[float] = []
    for clip, wanted in zip(pixels, target, strict=True):
        notes = [note for note in notes_of(wanted) if note.hidden]
        if notes:
            places = [(note.x, note.y) for note in notes]
            pictures.append(unroll(clip, places, notes[0].radius))
            truth.extend(note.approach for note in notes)
    return np.concatenate(pictures), np.array(truth)


def calibrate_faded(
    model: RingNetwork, pictures: np.ndarray, truth: np.ndarray, device: str
) -> None:
    """Fill the bias table: with HD a network reads towards the middle."""
    read, rows = TorchRings(model, device), []
    for start in range(0, len(truth), 256):
        part = slice(start, start + 256)
        answers = read(pictures[part])[:, FADES]
        for both, wanted in zip(answers, truth[part], strict=True):
            errors = [
                faded_approach(ring) - wanted
                for ring, _ in listed_in_both(both, SAME_FADED)
            ]
            nearest = min(errors, key=abs, default=np.inf)
            if abs(nearest) < SAME_NOTE:
                rows.append((True, wanted, nearest))
    table = bias_of(np.array(rows).reshape(-1, 3))
    model.faded_bias.copy_(torch.from_numpy(table))


def _recorded(job: tuple[Arrays, int]) -> Arrays:
    (pixels, target, judged), seed = job
    rng = np.random.default_rng((12, seed))
    pixels = pixels.copy()
    distract(pixels, rng)
    return examples(pixels, target, judged, rng)


def recorded_examples(pool, waiting_most: int) -> Arrays:
    """Every recorded frame that training may read, unrolled beforehand."""
    pixels, target, judged = real_frames(Shape())
    jobs = (
        ((pixels[part], target[part], judged[part]), part.start + n)
        for n in range(REAL_PASSES)
        for part in (
            slice(start, start + 256) for start in range(0, len(pixels), 256)
        )
    )
    parts = in_order(pool, _recorded, jobs, waiting_most)
    pictures, wanted, weight = map(np.concatenate, zip(*parts, strict=True))
    return pictures, wanted, weight


def _errors(odds, wanted, weight):
    """Cross-entropy that cares most about what is still wrong."""
    error = functional.binary_cross_entropy_with_logits(
        odds, wanted, reduction="none"
    )
    wrong = (wanted - odds.sigmoid()).abs().detach()
    return weight * wrong * error


def _either_way(odds, wanted, weight):
    """The error of two answers, where lines that touch may swap places.

    Which of two notes goes first is for the network to decide. A rule would
    leave it in doubt wherever the rule changes, and it would tell of one note
    twice, or not at all.
    """
    swapped = _errors(odds, wanted.flip(1), weight.flip(1)).sum(1)
    errors = _errors(odds, wanted, weight).sum(1)
    lines = wanted.amax(1) > EMPTY
    begins = lines & ~functional.pad(lines, (1, 0))[:, :-1]
    groups = begins.cumsum(1) * lines  # 0 where there is no line.
    sums = errors.new_zeros(2, len(odds), odds.shape[2])
    sums[0].scatter_add_(1, groups, errors)
    sums[1].scatter_add_(1, groups, swapped)
    return sums.amin(0).sum()


def ring_loss(odds, wanted, weight):
    """The error of all answers for one place."""
    parts = odds, wanted, weight
    pairs = sum(
        _either_way(*(part[:, list(kinds)] for part in parts))
        for kinds in (RINGS, FADES)
    )
    edges = _errors(*(part[:, EDGE] for part in parts)).sum()
    return (pairs + edges) / len(odds)


def mistakes(
    odds, wanted, weight, close: float, same: float
) -> tuple[int, int, int]:
    """Count the lines, those not listed, and those listed but not there.

    Both come as two answers, and every line counts for one listed line.
    """
    beside = np.pad(wanted, ((0, 0), (1, 1)))
    peaks = wanted > 0.7
    peaks &= (wanted >= beside[:, :-2]) & (wanted > beside[:, 2:])
    lines = np.nonzero(peaks)[1]
    found = [bin_at(radius) for radius, _ in listed_in_both(odds, same)]
    left = set(range(len(found)))
    missed = 0
    for line in lines:
        gaps = {n: abs(found[n] - line) for n in left}
        nearest = min(gaps, key=gaps.__getitem__, default=None)
        if nearest is None or gaps[nearest] > close:
            missed += 1
        else:
            left.remove(nearest)
    asked = weight.min(0) == 1
    invented = sum(asked[round(found[n])] for n in left)
    return len(lines), missed, int(invented)


class Trainer(PictureLearner):
    """The learner of the ring network."""

    def __init__(self, settings: Settings):
        torch.manual_seed(7)
        kept = asdict(settings)
        for name in ("workers", "device"):
            del kept[name]
        if settings.start_from:
            model = load_rings(settings.start_from, settings.device)
        else:
            model = RingNetwork().to(settings.device)
        super().__init__(
            model,
            ring_loss,
            Recipe(settings.chunks * settings.batches, settings.learning_rate),
            kept,
        )

    def trained(self) -> RingNetwork:
        network = RingNetwork()
        network.load_state_dict(self.average.module.state_dict())
        return network

    def examine(self, arrays: Arrays) -> dict:
        """The loss, and shares of all notes, on clips never trained on."""
        losses = []
        kinds = {
            "ring": (RINGS, CLOSE, SAME_RING),
            "faded": (FADES, FADED_CLOSE, SAME_FADED),
        }
        counts = {name: np.zeros(3) for name in kinds}
        for answer in self.answers(arrays, 512):
            losses.append(ring_loss(*answer).item())
            for name, (lines, close, same) in kinds.items():
                rows = (part[:, lines].cpu().numpy() for part in answer)
                for odds, wanted, weight in zip(*rows, strict=True):
                    counts[name] += mistakes(odds, wanted, weight, close, same)
        entry = {"held_out": round(float(np.mean(losses)), 4)}
        for name, count in counts.items():
            # Plain numbers: a checkpoint holds them, and loads nothing else.
            total, missed, invented = count.tolist()
            entry[f"{name}_missed"] = round(missed / max(1, total), 4)
            entry[f"{name}_invented"] = round(invented / max(1, total), 4)
        return entry


def mix(number: int, fresh: Arrays, real: Arrays, settings) -> list[Batch]:
    """Add recorded notes and shuffle; the number seeds all randomness."""
    rng = np.random.default_rng((6, number))
    chosen = rng.choice(len(real[0]), settings.real_per_chunk, replace=False)
    parts = [
        np.concatenate([new, old[chosen]])
        for new, old in zip(fresh, real, strict=True)
    ]
    order = rng.permutation(len(parts[0]))
    return [
        batch_of(*(part[index] for part in parts))
        for index in np.array_split(order, settings.batches)
    ]


def batches_of(
    trainer: Trainer, settings: Settings, chunks: Iterator[Arrays], real
) -> Iterator[list[Batch]]:
    for number, fresh in enumerate(chunks, trainer.done):
        yield mix(number, fresh, real, settings)


def train(output: Path, settings: Settings) -> bool:
    """Train, or continue the interrupted run of the same name."""
    path, stop = checkpoint_path(output), StopRequest()
    trainer = Trainer(settings)
    resume(trainer, path, settings.chunks)
    with worker_pool(settings.workers) as pool:
        real = recorded_examples(pool, settings.workers + 2)
        unseen = pool.map(
            render_examples,
            [
                (EXAM, settings.chunk, HELD_OUT_SEED + i)
                for i in range(HELD_OUT_CHUNKS)
            ],
        )
        jobs = (
            (TRAINING, settings.chunk, 1000 + number)
            for number in range(trainer.done, settings.chunks)
        )
        chunks = in_order(pool, render_examples, jobs, settings.workers + 2)
        pictures, wanted, weight = map(
            np.concatenate, zip(*unseen, strict=True)
        )
        finished = run(
            trainer,
            batches_of(trainer, settings, chunks, real),
            partial(trainer.examine, (pictures, wanted, weight)),
            Pace(settings.chunks),
            lambda: checkpoint.save(path, trainer.state()),
            lambda: stop.asked,
        )
        if not finished:
            pool.shutdown(cancel_futures=True)
            print(f"Stopped at chunk {trainer.done}; run again to continue")
            return False
        network = trainer.trained()
        faded = pool.map(faded_notes, calibration_jobs(settings.chunk))
        shown, truth = map(np.concatenate, zip(*faded, strict=True))
        calibrate_faded(network, shown, truth, settings.device)
    save_rings(output, network)
    write_report(output, "ring_reader", trainer)
    checkpoint.remove(path)
    return True
