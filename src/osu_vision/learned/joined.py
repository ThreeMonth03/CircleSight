"""Notes with HD that lie on one spot, as all their pictures tell of them.

One picture of a stack misses a note at times, or tells of one twice. But all
pictures of a note say that it is due at the same moment, and what is wrong in
one of them is not repeated by the others. So each picture has a vote.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from osu_vision.perception.reading import Detection
from osu_vision.perception.rings import FADED_DOUBTS

# Where notes stay for longer, two of a stack are too close for this: what the
# pictures tell of one is spread over a share of that time.
QUICK_MS = 560.0
SPREAD, LEAST_SPREAD_MS = 0.03, 4.0  # The share, one standard deviation.
SEEN = 0.42, 0.84  # Approaches at which every note should be told.
ENOUGH, FEWEST_LOOKS = 0.3, 2  # The share of those pictures, and how many.
NEAR = 0.065  # Of two notes closer than this share, only one is true.
ONE_SPOT = 0.55  # In note radii.
VOTED = 0.1  # A picture that agrees less tells of another note.
KEPT_MS = 100.0  # After a note was due.
# Approaches at which a note that fades is read without leaning to one side:
# it has just come to its full brightness, or it has begun to go.
FAIR, FEWEST_FAIR = (0.45, 0.7), 3


@dataclass(frozen=True)
class Told:
    head: Detection
    due_ms: float
    seen_ms: float  # When a picture showed it last,
    line: Detection  # and what was read there.
    backed: float  # The share of the pictures that tell of it.


def _surety(head: Detection) -> float:
    """From a half to one."""
    sure, unsure = FADED_DOUBTS
    return 0.5 + 0.5 * min(1, max(0, (unsure - head.doubt) / (unsure - sure)))


class Joined:
    def __init__(self) -> None:
        self._looks: deque[tuple[float, list[Detection]]] = deque()

    def look(
        self, now_ms: float, heads: Sequence[Detection], stay_ms: float
    ) -> tuple[list[Told], list[Detection]]:
        """The notes that all pictures tell of, and what is too new to say."""
        self._looks.append((now_ms, [head for head in heads if head.hidden]))
        while self._looks[0][0] < now_ms - stay_ms - KEPT_MS:
            self._looks.popleft()
        times = np.array(
            [at_ms - now_ms for at_ms, _ in self._looks], np.float32
        )
        counts = [len(lines) for _, lines in self._looks]
        lines = [line for _, lines in self._looks for line in lines]
        if not lines:
            return [], []
        of_look = np.repeat(np.arange(len(times)), counts)
        approaches = np.array([line.approach for line in lines], np.float32)
        dues = times[of_look] + np.float32(stay_ms) * approaches  # From now.
        x, y, radii, surety = np.array(
            [(line.x, line.y, line.radius, _surety(line)) for line in lines],
            np.float32,
        ).T

        # How much each line [row] is backed by each other one [column].
        spread_ms = max(LEAST_SPREAD_MS, SPREAD * stay_ms)
        apart = (dues[:, None] - dues) / spread_ms
        votes = np.exp(-(apart**2) / 2) * surety
        away = (x[:, None] - x) ** 2 + (y[:, None] - y) ** 2
        here = away < (ONE_SPOT * radii[:, None]) ** 2
        votes *= here
        begins = np.flatnonzero(np.diff(of_look, prepend=-1))
        by_look = np.zeros((len(lines), len(times)), votes.dtype)
        by_look[:, of_look[begins]] = np.maximum.reduceat(votes, begins, 1)
        left = (dues[:, None] - times) / stay_ms
        asked = (left > SEEN[0]) & (left < SEEN[1])
        many = asked.sum(1)
        share = (by_look * asked).sum(1) / np.maximum(many, 1)

        chosen: list[int] = []
        for line in np.argsort(-share, kind="stable"):
            if share[line] < ENOUGH:
                break
            if many[line] >= FEWEST_LOOKS and not any(
                abs(dues[line] - dues[other]) < NEAR * stay_ms
                and here[line, other]
                for other in chosen
            ):
                chosen.append(int(line))
        told = []
        for line in chosen:
            voters = votes[line] * (votes[line] > VOTED)
            voters *= voters >= by_look[line][of_look]  # One of each picture.
            last = int(np.flatnonzero(voters)[-1])
            fair = voters * (approaches > FAIR[0]) * (approaches < FAIR[1])
            if np.count_nonzero(fair) >= FEWEST_FAIR:
                left_ms = float(fair @ dues / fair.sum())
            else:
                left_ms = float(voters @ dues / voters.sum())
            voters /= voters.sum()
            head = replace(
                lines[last],
                x=float(voters @ x),
                y=float(voters @ y),
                approach=left_ms / stay_ms,
            )
            seen_ms = self._looks[of_look[last]][0]
            backed = float(share[line])
            told.append(
                Told(head, now_ms + left_ms, seen_ms, lines[last], backed)
            )
        latest = range(len(lines) - counts[-1], len(lines))
        new = [
            lines[line]
            for line in latest
            if many[line] < FEWEST_LOOKS
            and not any(votes[line, other] > VOTED for other in chosen)
        ]
        return told, new
