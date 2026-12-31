"""Subpixel drawing helpers shared by every synthetic picture."""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

from osu_vision.frame import HEIGHT, WIDTH

CYAN = 235, 235, 20  # The glow of the cursor of the lab.
SHIFT = 4  # OpenCV fixed-point fractional bits, for subpixel drawing.
# FL as in lazer: it is dark from 1.4 radii on, and dim while a slider is held.
LIGHT_EDGE, LIGHT_DIMMED = 0.4, 0.2
_ROWS, _COLUMNS = np.mgrid[:HEIGHT, :WIDTH].astype(np.float32)


def fixed(point) -> tuple[int, int]:
    x, y = (round(float(v) * (1 << SHIFT)) for v in point)
    return x, y


def fixed_line(points) -> np.ndarray:
    return np.round(np.asarray(points) * (1 << SHIFT)).astype(np.int32)


def blend(image, draw: Callable[[np.ndarray], None], alpha: float) -> None:
    if alpha >= 0.99:
        draw(image)
    elif alpha > 0.01:
        layer = image.copy()
        draw(layer)
        cv2.addWeighted(layer, alpha, image, 1 - alpha, 0, dst=image)


def _box(centre, reach: float) -> tuple[slice, slice]:
    column, row = float(centre[0]), float(centre[1])
    return (
        slice(max(0, int(row - reach)), max(0, int(row + reach) + 2)),
        slice(max(0, int(column - reach)), max(0, int(column + reach) + 2)),
    )


def ring(image, centre, radius, colour, width, alpha) -> None:
    """Draw a circle outline `width` pixels wide, or a disc when negative.

    OpenCV only knows whole pixels, which would merge the thin outlines of
    stacked notes; here every pixel gets the share the ring covers.
    """
    reach = radius + max(0.0, width) / 2 + 1
    box = _box(centre, reach)
    part = image[box]
    if alpha <= 0.01 or not part.size:
        return
    across, down = _COLUMNS[box] - centre[0], _ROWS[box] - centre[1]
    apart = cv2.magnitude(across.astype(np.float32), down.astype(np.float32))
    if width < 0:
        cover = radius + 0.5 - apart
    else:
        cover = width / 2 + 0.5 - np.abs(apart - radius)
    cover = (np.clip(cover, 0, min(1.0, abs(width))) * alpha)[..., None]
    part[:] = part + (np.array(colour, np.float32) - part) * cover


def _away_from(line: np.ndarray, reach: float) -> tuple[tuple, np.ndarray]:
    """A part of the picture, and how far its pixels are from a line.

    Those further than `reach` are only known to be further.
    """
    points = np.asarray(line, np.float32)[:, None]
    corners = cv2.approxPolyDP(points, 0.05, False)[:, 0]
    middle = (corners.min(0) + corners.max(0)) / 2
    box = _box(middle, float(np.ptp(corners, 0).max()) / 2 + reach)
    across, down = _COLUMNS[box], _ROWS[box]
    away = np.full(across.shape, np.float32(reach + 1))
    if not away.size:
        return box, away
    left, top = across[0, 0], down[0, 0]
    ends = zip(corners[:-1], corners[1:], strict=True)
    for start, end in ends if len(corners) > 1 else [(corners[0],) * 2]:
        low = np.minimum(start, end) - (left, top) - reach
        high = np.maximum(start, end) - (left, top) + reach + 2
        near = (
            slice(max(0, int(low[1])), max(0, int(high[1]))),
            slice(max(0, int(low[0])), max(0, int(high[0]))),
        )
        x, y = across[near] - start[0], down[near] - start[1]
        way = end - start
        along = (x * way[0] + y * way[1]) / max(1e-6, float(way @ way))
        along = np.clip(along, 0, 1)
        far = cv2.magnitude(x - along * way[0], y - along * way[1])
        if far is not None:
            np.minimum(away[near], far, out=away[near])
    return box, away


def tube(image, line, border, colour, middle, rim, alpha) -> None:
    """A slider body: its border, and inside it from the middle to the rim.

    `border` is how far the border reaches from the line, outside and inside.
    OpenCV draws thick lines two pixels too wide, so that the border stood
    beside the outline of a note on its end instead of on it.
    """
    if alpha <= 0.01:
        return
    outside, inside = border
    box, away = _away_from(line, outside + 1)
    part = image[box]
    if not part.size:
        return
    share = np.clip(away / inside, 0, 1)[..., None]
    tones = np.float32(middle) * (1 - share) + np.float32(rim) * share
    edge = np.clip(away - inside + 0.5, 0, 1)[..., None]
    tones += (np.float32(colour) - tones) * edge
    cover = np.clip(outside + 0.5 - away, 0, 1)[..., None] * min(1.0, alpha)
    part[:] = part + (tones - part) * cover


def text(image, words, origin, size, level) -> None:
    spot = (int(origin[0]), int(origin[1]))
    cv2.putText(image, words, spot, 0, size, (level,) * 3, 1, cv2.LINE_AA)


def cursor(image, point, previous, size=1.0, glow=CYAN) -> None:
    """A bright dot in a glow with a short trail behind it.

    By itself it looks as in the lab. Its size there is 1.
    """
    line, spot = cv2.LINE_AA, fixed(point)
    halo, core = (round(size * (part << SHIFT)) for part in (6, 3))
    tail = tuple(max(0, part - 35) for part in glow)
    layer = np.zeros_like(image)
    width = max(1, round(5 * size))
    cv2.line(layer, fixed(previous), spot, tail, width, line, SHIFT)
    cv2.circle(layer, spot, halo, glow, -1, line, SHIFT)
    layer = cv2.GaussianBlur(layer, (5, 5), 1.4)
    cv2.circle(layer, spot, core, (255, 255, 235), -1, line, SHIFT)
    np.maximum(image, layer, out=image)


def spotlight(image: np.ndarray, centre, radius: float, dimmed: bool) -> None:
    """The FL mod: full light up to the radius, then a soft edge."""
    apart = np.hypot(_COLUMNS - centre[0], _ROWS - centre[1])
    edge = np.clip((apart / radius - 1) / LIGHT_EDGE, 0, 1)
    light = 1 - edge * edge * (3 - 2 * edge)
    image[:] = image * (light * (LIGHT_DIMMED if dimmed else 1))[..., None]
