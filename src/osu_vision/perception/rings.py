"""Tell the notes on one spot apart, and when each of them is due.

The detector finds notes well, but where several lie on one spot it blends
them into one wrong reading. Unrolled around the centre of a note, its own
approach ring is a straight line, while the rings of notes beside it are
waves. A second, small network lists the straight lines. With HD there are no
rings: there it lists the notes by how far each has faded in and out.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Protocol

import cv2
import numpy as np

from osu_vision.frame import ring_approach
from osu_vision.perception.ball_circles import BallCircles
from osu_vision.perception.reading import Detection, unbiased

ANGLES, RADII = 64, 83
# In note radii: well inside a note, and just outside a ring that appears.
NEAREST, FARTHEST = 0.2, 4.3
# The answers: approach rings, the edge of the note itself, and with HD the
# rings that the notes would have. There are two answers for each, and notes
# that are due right after each other are told in different ones: in one answer
# their lines would run together.
RING, EDGE, FADED, OTHER_RING, OTHER_FADED = range(5)
RINGS, FADES = (RING, OTHER_RING), (FADED, OTHER_FADED)
ENOUGH = 0.4  # The probability from which on a line counts.
# A network in doubt which answer a line belongs to puts some of it in both.
# Lines so close, in note radii, are one unless both together are this sure.
DOUBTFUL, SURE_OF_TWO = 0.2, 1.2
SAME_RING, SAME_FADED = 0.05, 0.1
# Readings from two places are of one ring when both the places and the values
# are close.
SAME_PLACE_PX, SAME_APPROACH = 4.0, 0.03
# With HD every place of a stack tells of all its notes, up to this many note
# radii away, and what two places tell of one note differs more.
SAME_STACK, SAME_FADING = 0.55, 0.04
# Approaches at which notes with HD can be seen well enough to be labelled.
FADED_SEEN = 0.4, 0.87
RING_DOUBTS, FADED_DOUBTS = (0.006, 0.036), (0.02, 0.05)  # Sure, unsure.
# At least, where the detector is unsure and no line is listed: nine in ten of
# these are no notes.
UNREAD_DOUBT = 0.2
# Measured edges until the size counts as known, and how far the detector may
# disagree with it. The network learned to cope with 12 percent.
FEWEST_SIZES, SIZE_LIMIT = 20, 0.1
# A head whose size is this far off the known one is no note, as the cursor
# passes for a small one at times. When only such heads are there for so long,
# another map has begun.
ODD_SIZE, ANOTHER_MAP_MS = 0.3, 100.0
# So many of the latest notes tell whether HD is on, and that takes a few of
# them: a picture behind the playfield can pass for one or two. Nobody turns
# HD on in the middle of a song, so many count. Bends of sliders can pass for
# faded notes too, but the detector is less sure of them.
LATEST, FEWEST_FADED, SURE = 40, 4, 0.65

# Where brightness is measured, in note radii: inside, on the edge, around.
LIGHT_AT = (0.3, 0.8), (0.88, 1.04), (1.15, 1.4)

_TURN = np.arange(ANGLES, dtype=np.float32) * (2 * np.pi / ANGLES)
_OUTWARDS = np.linspace(NEAREST, FARTHEST, RADII, dtype=np.float32)
_ACROSS = np.cos(_TURN)[:, None] * _OUTWARDS
_DOWN = np.sin(_TURN)[:, None] * _OUTWARDS


class RingReader(Protocol):
    """Unrolled pictures in; for each its answers, as odds per radius."""

    faded_bias: np.ndarray  # The typical error with HD, at BIAS_KNOTS.

    def __call__(self, pictures: np.ndarray) -> np.ndarray: ...


def bin_at(radius):
    """Where in the unrolled picture a line of this radius stands."""
    return (radius - NEAREST) / (FARTHEST - NEAREST) * (RADII - 1)


def radius_at(place):
    return place / (RADII - 1) * (FARTHEST - NEAREST) + NEAREST


def faded_radius(approach):
    """Where the network answers for a note with HD, which has no ring."""
    return 1 + 2.84 * approach


def faded_approach(radius):
    return (radius - 1) / 2.84


def unroll(pixels: np.ndarray, places, radii) -> np.ndarray:
    """Pictures of (angle, radius, channel) around each place."""
    places = np.asarray(places, np.float32).reshape(-1, 2)
    size = np.broadcast_to(np.float32(radii), len(places))[:, None, None]
    x = (places[:, 0, None, None] + size * _ACROSS).reshape(-1, RADII)
    y = (places[:, 1, None, None] + size * _DOWN).reshape(-1, RADII)
    # OpenCV looks up at most four channels at once, and a frame has three.
    channels = pixels.shape[2]
    frames = [
        np.empty((*pixels.shape[:2], 3), pixels.dtype)
        for _ in range(0, channels, 3)
    ]
    same = np.repeat(np.arange(channels), 2).tolist()  # From where, to where.
    cv2.mixChannels([pixels], frames, same)
    parts = [cv2.remap(frame, x, y, cv2.INTER_LINEAR) for frame in frames]
    joined = np.concatenate(parts, 2)
    return joined.reshape(len(places), ANGLES, RADII, channels)


def lights(pictures: np.ndarray) -> np.ndarray:
    """How bright each place is by now, [places, len(LIGHT_AT)], up to 1.

    Notes that hide each other still add to it, and it falls when the last of
    them fades. The newest picture comes first in the channels.
    """
    some = pictures[:, ::4]  # A quarter of the angles will do.
    parts = [
        some[:, :, slice(*np.searchsorted(_OUTWARDS, ends)), :3].mean(
            (1, 2, 3)
        )
        for ends in LIGHT_AT
    ]
    return np.stack(parts, 1) / 255


def listed(
    odds: np.ndarray, enough: float = ENOUGH
) -> list[tuple[float, float]]:
    """The radius and the probability of every line in one answer.

    The network learned lines with the profile of a bell curve. The logarithm
    of one is a parabola, and three values of that tell where its top is, even
    when the next line begins right beside it.
    """
    chance = 1 / (1 + np.exp(-odds.astype(np.float64)))
    beside = np.pad(chance, 1)
    peak = (chance >= beside[:-2]) & (chance > beside[2:]) & (chance > enough)
    found = []
    for middle in np.nonzero(peak)[0]:
        place = float(middle)
        if 0 < middle < RADII - 1:
            before, top, after = np.log(chance[middle - 1 : middle + 2])
            place += (before - after) / (2 * (before - 2 * top + after))
        found.append((float(radius_at(place)), float(chance[middle])))
    return found


def listed_in_both(odds: np.ndarray, same: float) -> list[tuple[float, float]]:
    """The radius and the probability of every line in a pair of answers."""
    lines, others = (listed(line, DOUBTFUL) for line in odds)
    for n, (radius, chance) in enumerate(lines):
        gaps = [abs(other - radius) for other, _ in others]
        nearest = int(np.argmin(gaps)) if gaps else 0
        if not gaps or gaps[nearest] > same:
            continue
        other, more = others[nearest]
        if chance + more < SURE_OF_TWO:
            del others[nearest]
            middle = (radius * chance + other * more) / (chance + more)
            lines[n] = middle, min(1.0, chance + more)
    return [line for line in lines + others if line[1] > ENOUGH]


def _together(a: Detection, b: Detection) -> bool:
    most = SAME_PLACE_PX
    if a.hidden and b.hidden:
        most = max(most, SAME_STACK * a.radius)
    return math.hypot(a.x - b.x, a.y - b.y) < most


def _among(head: Detection, others: Iterable[Detection]) -> bool:
    return any(_together(head, other) for other in others)


def _edge(odds: np.ndarray) -> float | None:
    """The size of the note itself, unless other notes cover it."""
    lines = listed(odds)
    return max(lines, key=lambda line: line[1])[0] if lines else None


class RingEye:
    """Replace the approach of every head by the rings that are there.

    An approach is the size of a ring compared with that of its note, so an
    error of the note size shifts all of them. All notes of a map are equally
    large, which is why the measured edges are remembered.
    """

    def __init__(self, read: RingReader):
        self._read = read
        self._sizes: deque[float] = deque(maxlen=300)  # In frame pixels.
        self._strange_ms: float | None = None  # Since when no head fits.
        self._latest: deque[Detection] = deque(maxlen=LATEST)
        self._circles = BallCircles()

    def _known(self, heads: list[Detection], now_ms: float) -> float | None:
        """The remembered size, unless the detector sees only other ones.

        A wrong size makes the wrong lines look like edges, so without this
        doubt a bad start would confirm itself for ever.
        """
        if len(self._sizes) < FEWEST_SIZES:
            return None
        known = float(np.median(self._sizes))
        if not heads:
            return known
        if any(abs(head.radius / known - 1) < SIZE_LIMIT for head in heads):
            self._strange_ms = None
            return known
        if self._strange_ms is None:
            self._strange_ms = now_ms
        elif now_ms - self._strange_ms > ANOTHER_MAP_MS:
            self._sizes.clear()
            self._strange_ms = None
        return None

    def _hd_is_on(self, heads: list[Detection]) -> bool:
        """Whether notes have no rings, by the latest away from any ball."""
        for head in heads:
            if head.score < SURE or self._circles.near(head):
                continue
            others = [
                note
                for note in self._latest
                if math.hypot(note.x - head.x, note.y - head.y)
                > head.radius / 2
            ]
            self._latest = deque([*others, head], maxlen=LATEST)
        faded = sum(note.hidden for note in self._latest)
        return faded >= FEWEST_FADED and 2 * faded > len(self._latest)

    def look(
        self,
        heads: list[Detection],
        pixels: np.ndarray,
        balls: Sequence[Detection] = (),
        now_ms: float = 0.0,
        unsure: Sequence[Detection] = (),
    ) -> tuple[list[Detection], list[Detection]]:
        """The notes that are there, and what may be one.

        A spot with more notes than heads gets the missing ones. Heads for
        which nothing is listed keep their first reading, unless that came
        from the circle around a ball: with HD only the first note of a map
        has a ring, and anything like one beside a ball is that.
        """
        self._circles.add(now_ms, balls)
        circles: list[Detection] = []
        if self._hd_is_on(heads):
            circles = [
                head
                for head in heads
                if not head.hidden and self._circles.near(head)
            ]
            heads = [
                replace(head, hidden=True) if head in circles else head
                for head in heads
            ]
        unsure = [maybe for maybe in unsure if not _among(maybe, heads)]
        if not heads and not unsure:
            return [], []
        known = self._known(heads, now_ms)
        if known:
            heads = [
                head
                for head in heads
                if abs(head.radius / known - 1) < ODD_SIZE
            ]
        assumed = known or float(
            np.median([head.radius for head in heads or unsure])
        )
        places = [(head.x, head.y) for head in [*heads, *unsure]]
        pictures = unroll(pixels, places, assumed)
        every = self._read(pictures)
        lit = [
            replace(head, light=tuple(light))
            for head, light in zip(
                [*heads, *unsure], lights(pictures).tolist(), strict=True
            )
        ]
        answers = every[: len(heads)]
        edges = [_edge(answer[EDGE]) for answer in answers]
        seen = [edge for edge in edges if edge]
        self._sizes.extend(assumed * edge for edge in seen)
        size = float(np.median(seen)) if seen and not known else 1.0
        asked = [
            replace(head, radius=assumed * edge if edge else head.radius)
            for head, edge in zip(lit, edges, strict=False)
        ]
        told = [
            self._lines(head, answer, size)
            for head, answer in zip(asked, answers, strict=True)
        ]
        found = [_note(line, asked) for line in _once_each(told)]
        unread = [
            head
            for head in asked
            if not _among(head, circles) and not _among(head, found)
        ]
        # What was thrown away here may be a note all the same.
        bare = [head for head in circles if not _among(head, found)]
        maybes = zip(lit[len(heads) :], every[len(heads) :], strict=True)
        return unread + found, self._perhaps(maybes, bare, size)

    def _perhaps(
        self,
        maybes: Iterable[tuple[Detection, np.ndarray]],
        bare: list[Detection],
        size: float,
    ) -> list[Detection]:
        """First those with a line, then the others, which are `bare`."""
        confirmed, bare = [], list(bare)
        for maybe, answer in maybes:
            lines = self._lines(maybe, answer, size)
            confirmed += [_timed(line, maybe) for line in lines]
            if not lines:
                bare.append(maybe)
        bare.sort(key=lambda head: -head.score)
        return confirmed + [
            replace(head, doubt=max(head.doubt, UNREAD_DOUBT)) for head in bare
        ]

    def _lines(
        self, head: Detection, answer: np.ndarray, size: float
    ) -> list[_Line]:
        listed = (
            _faded(answer, self._read.faded_bias)
            if head.hidden
            else _ringed(answer, size)
        )
        return [_Line(chance, approach, head) for approach, chance in listed]


def _ringed(answer: np.ndarray, size: float) -> Iterator[tuple[float, float]]:
    """The approach rings at one place, as (approach, probability)."""
    for ring, chance in listed_in_both(answer[list(RINGS)], SAME_RING):
        yield ring_approach(ring / size), chance


def _faded(
    answer: np.ndarray, bias: np.ndarray
) -> Iterator[tuple[float, float]]:
    """The notes with HD at one place, as (approach, probability)."""
    for ring, chance in listed_in_both(answer[list(FADES)], SAME_FADED):
        approach = faded_approach(ring)
        # Fainter notes had no label, so their readings stop at the limits.
        if FADED_SEEN[0] + 0.02 < approach < FADED_SEEN[1]:
            yield unbiased(approach, bias), chance


@dataclass(frozen=True)
class _Line:
    """One note as it was read at the place of a head."""

    chance: float
    approach: float
    head: Detection


def _once_each(told: list[list[_Line]]) -> list[_Line]:
    """All notes without repetitions, each from where it was read best.

    Heads on one spot tell of the same notes, but one place never tells of a
    note twice. So every line of the next place pairs up with at most one of
    those that are known, the closest first.
    """
    found: list[_Line] = []
    for lines in sorted(told, key=lambda lines: -sum(x.chance for x in lines)):
        pairs = sorted(
            (abs(line.approach - known.approach), new, old)
            for new, line in enumerate(lines)
            for old, known in enumerate(found)
            if abs(line.approach - known.approach)
            < (SAME_FADING if line.head.hidden else SAME_APPROACH)
            and _together(line.head, known.head)
        )
        left, taken = dict(enumerate(lines)), set[int]()
        for _, new, old in pairs:
            if new in left and old not in taken:
                taken.add(old)
                line = left.pop(new)
                found[old] = max(found[old], line, key=lambda x: x.chance)
        found.extend(left.values())
    return found


def _note(line: _Line, asked: list[Detection]) -> Detection:
    """The line as a note of its own."""
    head = line.head
    # The detector told sliders from circles: ask its closest reading.
    alike = min(
        (
            other
            for other in asked
            if other.hidden == head.hidden and _together(other, head)
        ),
        key=lambda other: abs(other.approach - line.approach),
    )
    return _timed(line, replace(alike, x=head.x, y=head.y))


def _timed(line: _Line, note: Detection) -> Detection:
    """This note with the time that the line tells."""
    sure, unsure = FADED_DOUBTS if line.head.hidden else RING_DOUBTS
    doubt = sure + (unsure - sure) * (1 - line.chance)
    return replace(note, approach=line.approach, doubt=doubt)
