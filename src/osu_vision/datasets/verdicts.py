"""The marks a judgement leaves on the field: 100, 50, a cross, or nothing.

They stay for a second where the note was, so in a crowded place they cover
the notes that come next. Times are in map milliseconds and sizes in radii,
from the source of the game and full-screen recordings.
"""

from __future__ import annotations

import cv2
import numpy as np

from osu_vision.datasets import drawing

GREAT, OK, MEH, MISS = 300, 100, 50, 0
FADE_IN_MS, STAYS_MS, FADE_OUT_MS = 120.0, 500.0, 600.0
LOST_END_STAYS_MS = 250.0
MARK_MS = STAYS_MS + FADE_OUT_MS
FALL_START, FALL = -0.08, 1.25  # A cross sinks while it fades.
SHRINK_MS, SHRINKS_FROM = 100.0, 1.6
CROSS_ARM, SMALL_CROSS_ARM = 0.38, 0.11
TEXT_WIDTH_PER_LETTER = 0.25
COLOURS = {GREAT: (255, 190, 80), OK: (90, 235, 110), MEH: (215, 90, 180)}
CROSS_COLOUR, SMALL_CROSS_COLOUR = (60, 60, 240), (190, 190, 225)


def opacity(elapsed: float, stays: float = STAYS_MS) -> float:
    if elapsed <= 0:
        return 0.0
    going = 1 - (elapsed - stays) / FADE_OUT_MS
    return float(np.clip(min(elapsed / FADE_IN_MS, going), 0, 1))


def _cross(image, centre, arm: float, colour, alpha: float) -> None:
    x, y = float(centre[0]), float(centre[1])
    thick = max(1, round(arm * 0.6))

    def draw(layer):
        for side in (-arm, arm):
            top = drawing.fixed((x - side, y - arm))
            foot = drawing.fixed((x + side, y + arm))
            line, shift = cv2.LINE_AA, drawing.SHIFT
            cv2.line(layer, top, foot, colour, thick, line, shift)

    drawing.blend(image, draw, alpha)


def _number(image, centre, words: str, radius: float, colour, alpha) -> None:
    font, thick = cv2.FONT_HERSHEY_SIMPLEX, 1
    (wide, _), _ = cv2.getTextSize(words, font, 1.0, thick)
    size = TEXT_WIDTH_PER_LETTER * len(words) * radius / wide
    (wide, high), _ = cv2.getTextSize(words, font, size, thick)
    spot = round(centre[0] - wide / 2), round(centre[1] + high / 2)
    drawing.blend(
        image,
        lambda layer: cv2.putText(
            layer, words, spot, font, size, colour, thick, cv2.LINE_AA
        ),
        alpha,
    )


def draw_verdict(image, centre, radius: float, result: int, elapsed) -> None:
    alpha = opacity(elapsed)
    if alpha <= 0:
        return
    if result != MISS:
        colour = COLOURS[result]
        _number(image, centre, str(result), radius, colour, alpha)
        return
    grown = max(1.0, SHRINKS_FROM - 0.6 * elapsed / SHRINK_MS)
    sunk = FALL_START + FALL * (elapsed / MARK_MS) ** 2
    centre = centre[0], centre[1] + sunk * radius
    _cross(image, centre, CROSS_ARM * grown * radius, CROSS_COLOUR, alpha)


def draw_lost_end(image, centre, radius: float, elapsed) -> None:
    """The small cross at the end of a slider that was let go."""
    alpha = opacity(elapsed, LOST_END_STAYS_MS)
    if alpha > 0:
        arm = SMALL_CROSS_ARM * radius
        _cross(image, centre, arm, SMALL_CROSS_COLOUR, alpha)
