"""What lies behind the notes: nothing, soft colours, or a detailed picture.

A map shows its picture dimmed while it is played, and brighter in a break.
Shapes in it can pass for notes, so the detector has to have seen some.
"""

from __future__ import annotations

import cv2
import numpy as np

from osu_vision.frame import HEIGHT, WIDTH

BLACK_SHARE, SOFT_SHARE = 0.45, 0.2  # The rest are pictures.
BRIGHTEST = 0.6  # Of a picture, as in a break.
SHAPES = 6, 70
WORDS = "5D Chess", "GET READY!", "Artist", "piece", "98.70%", "6", ">", "<"


def _soft(rng: np.random.Generator, brightest: int) -> np.ndarray:
    coarse = rng.integers(0, brightest, (4, 5, 3)).astype(np.uint8)
    size = WIDTH, HEIGHT
    return cv2.resize(coarse, size, interpolation=cv2.INTER_CUBIC)


def _spot(rng: np.random.Generator) -> tuple[int, int]:
    return int(rng.integers(0, WIDTH)), int(rng.integers(0, HEIGHT))


def _board(image, rng, colour) -> None:
    """Rows of small fields, like chess boards, windows or bricks."""
    left, top = _spot(rng)
    wide, high = (int(rng.integers(4, 22)) for _ in range(2))
    for row in range(int(rng.integers(3, 9))):
        for column in range(row % 2, int(rng.integers(4, 14)), 2):
            x, y = left + column * wide, top + row * high
            corner = x + wide - 1, y + high - 1
            cv2.rectangle(image, (x, y), corner, colour, -1)


def _disc(image, rng, colour) -> None:
    thick = int(rng.choice([-1, 1, 2, 4]))
    radius = int(rng.integers(3, 50))
    cv2.circle(image, _spot(rng), radius, colour, thick, cv2.LINE_AA)


def _block(image, rng, colour) -> None:
    size = rng.uniform(5, 110, 2).tolist()
    corners = cv2.boxPoints((_spot(rng), size, float(rng.uniform(0, 90))))
    cv2.fillPoly(image, [corners.astype(np.int32)], colour, cv2.LINE_AA)


def _stroke(image, rng, colour) -> None:
    thick = int(rng.integers(1, 6))
    cv2.line(image, _spot(rng), _spot(rng), colour, thick, cv2.LINE_AA)


def _word(image, rng, colour) -> None:
    font, size = cv2.FONT_HERSHEY_DUPLEX, float(rng.uniform(0.3, 2.0))
    words = str(rng.choice(WORDS))
    cv2.putText(image, words, _spot(rng), font, size, colour, 1, cv2.LINE_AA)


def _picture(rng: np.random.Generator) -> np.ndarray:
    image = _soft(rng, 256)
    kinds = _block, _stroke, _board, _word, _disc
    for _ in range(rng.integers(*SHAPES)):
        draw = kinds[rng.choice(len(kinds), p=[0.4, 0.25, 0.15, 0.12, 0.08])]
        draw(image, rng, tuple(rng.integers(0, 256, 3).tolist()))
    if rng.random() < 0.5:
        image = cv2.GaussianBlur(image, (0, 0), float(rng.uniform(0.4, 2)))
    # Most players dim it a lot; in a break it is always brighter.
    return (image * (BRIGHTEST * rng.random() ** 1.5)).astype(np.uint8)


def sample_backdrop(rng: np.random.Generator) -> np.ndarray:
    kind = rng.random()
    if kind < BLACK_SHARE:
        return np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    if kind < BLACK_SHARE + SOFT_SHARE:
        return _soft(rng, int(rng.integers(8, 75)))
    return _picture(rng)
