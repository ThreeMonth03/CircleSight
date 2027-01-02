"""Tell when the play has begun: before that the hands keep still.

On the loading screen the logo of the game looks like a note. A player that
went for it moved the cursor off the field again and again, and the game does
not begin while the cursor is moving there.
"""

from __future__ import annotations

from osu_vision.frame import CENTRE_X
from osu_vision.perception.reading import Detection

# Where the logo is, which depends on how much is written below it.
LOGO_ASIDE_PX, LOGO_TOP, LOGO_BOTTOM = 3.0, 50.0, 80.0
# The eyes read its radius as 10.9 to 11.7 in all real plays. Only notes of
# CS 6.7 to 7.5 are as large.
LOGO_RADIUS = 10.3, 12.3
# So long without the logo, and the play has begun. On a light picture the eyes
# miss it for up to 180 ms.
GONE_MS = 250.0
# So long without having seen it at all. Before that it may be yet to come.
ABSENT_MS = 1000.0


def _like_the_logo(head: Detection) -> bool:
    smallest, largest = LOGO_RADIUS
    return (
        abs(head.x - CENTRE_X) < LOGO_ASIDE_PX
        and LOGO_TOP < head.y < LOGO_BOTTOM
        and smallest < head.radius < largest
    )


class Curtain:
    """Closed while all that looks like a note may be the logo."""

    def __init__(self) -> None:
        self.up = False
        self._since_ms: float | None = None  # Without the logo.
        self._needed_ms = ABSENT_MS

    def look(self, now_ms: float, heads: list[Detection]) -> bool:
        """Whether it is up at this picture."""
        if self._since_ms is None:
            self._since_ms = now_ms
        if now_ms - self._since_ms >= self._needed_ms:
            self.up = True
        if not all(map(_like_the_logo, heads)):
            self.up = True
        if heads:
            self._since_ms, self._needed_ms = now_ms, GONE_MS
        return self.up
