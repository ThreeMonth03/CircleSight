"""How long notes stay on the screen, told by how bright a lone one is.

With HD a note comes up for 40 % of its stay and goes for 30 %, so its
brightness alone tells the whole time. The approaches that the ring reader
gives for such notes lean to one side, and in the real game to another one
than in the simulator. Brightness leans the same way in both.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from osu_vision.perception.reading import Detection

COMES, GOES = 0.4, 0.3  # Shares of the stay.
SAME_PX, LOST_MS = 3.0, 60.0
LONE = 3.2  # Nothing else may be this close, in note radii.
SURE = 0.6
FEWEST_LOOKS = 6
# How much of its coming and of its going must have been seen.
LEAST_COMING, LEAST_GOING = 0.15, 0.4
# A bright background is measured beside the note, and may differ below it.
MOST_AROUND = 0.3  # Of the brightness of the note.
MOST_ASTRAY = 0.06  # The typical error of a look, as a share of that too.
# The times that are tried, and by how much of them the peak may be off the
# brightest look.
STAYS_MS = np.geomspace(150.0, 3000.0, 76)
PEAKS = np.linspace(-0.2, 0.2, 21)
# The game draws notes darker until 400 ms before they are due, so a stay reads
# this much too short or too long. Measured on 63 songs, real and simulated.
LEANS_AT_MS = 430.0, 560.0, 600.0, 750.0, 1200.0, 1800.0
LEANS = 0.961, 0.961, 0.98, 1.02, 1.009, 1.0


@dataclass
class _Lone:
    x: float
    y: float
    alone: bool = True
    times: list[float] = field(default_factory=list)
    lights: list[tuple[float, float, float]] = field(default_factory=list)

    def is_at(self, head: Detection) -> bool:
        return np.hypot(self.x - head.x, self.y - head.y) < SAME_PX


class Fading:
    """Follows circles that nothing else comes near."""

    def __init__(self) -> None:
        self._followed: list[_Lone] = []

    def add(self, now_ms: float, heads: Sequence[Detection]) -> list[float]:
        """The stays told by notes that have just gone."""
        for head in heads:
            if head.score <= SURE:
                continue
            known = next((x for x in self._followed if x.is_at(head)), None)
            alone = _is_lone(head, heads) and not head.is_slider
            if known is None:
                if not (head.hidden and alone):
                    continue
                known = _Lone(head.x, head.y)
                self._followed.append(known)
            known.alone &= alone
            known.times.append(now_ms)
            known.lights.append(head.light)
        gone = [x for x in self._followed if now_ms - x.times[-1] > LOST_MS]
        self._followed = [x for x in self._followed if x not in gone]
        stays = [
            stay_told_by(np.array(one.times), np.array(one.lights))
            for one in gone
            if one.alone
        ]
        return [stay for stay in stays if stay]


def _is_lone(head: Detection, heads: Sequence[Detection]) -> bool:
    within = LONE * head.radius
    return not any(
        np.hypot(head.x - other.x, head.y - other.y) < within
        for other in heads
        if other is not head
    )


def stay_told_by(times: np.ndarray, lights: np.ndarray) -> float | None:
    """The stay whose coming and going fits these looks best, if it does."""
    if len(times) < FEWEST_LOOKS:
        return None
    around = float(np.median(lights[:, 2]))
    light = lights[:, :2].mean(1) - around
    times = times - times[0]
    stays = STAYS_MS[:, None, None]
    peaks = times[light.argmax()] + stays * PEAKS[:, None]
    shares = 1 + np.minimum(
        (times - peaks) / (COMES * stays), (peaks - times) / (GOES * stays)
    )
    shares = np.clip(shares, 0, 1)
    full = (shares @ light) / np.maximum((shares**2).sum(2), 1e-9)
    errors = ((full[..., None] * shares - light) ** 2).mean(2)
    best = errors.argmin(1)
    of_stay = errors.min(1)
    row = int(of_stay.argmin())
    if not 0 < row < len(STAYS_MS) - 1:
        return None
    brightest, peak = full[row, best[row]], peaks[row, best[row], 0]
    stay = float(STAYS_MS[row])
    if (
        brightest <= 0
        or around > MOST_AROUND * brightest
        or np.sqrt(of_stay[row]) > MOST_ASTRAY * brightest
        or peak < LEAST_COMING * COMES * stay
        or times[-1] - peak < LEAST_GOING * GOES * stay
    ):
        return None
    before, least, after = of_stay[row - 1 : row + 2]
    between = (before - after) / (2 * (before - 2 * least + after))
    stay *= (STAYS_MS[1] / STAYS_MS[0]) ** between
    return stay / float(np.interp(stay, LEANS_AT_MS, LEANS))
