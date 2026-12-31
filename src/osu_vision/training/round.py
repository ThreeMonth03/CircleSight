"""The way over several sliders that run at the same time.

The game looks at each slider only now and then: at its dots and turns, and
just before its end. One held key counts for all of them, so one cursor can
serve several if it goes from one such place to the next.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

# What a stop is worth. A lost end does not break the combo, a lost dot does,
# and a lost head costs most.
HEAD, DOT, END = 30, 3, 1
MOST_WAYS = 40  # As many ways are kept in mind from one place to the next.


@dataclass(frozen=True)
class Stop:
    """A place where the cursor has to be at some time between two."""

    from_ms: float
    until_ms: float
    spot: complex
    worth: int


@dataclass(frozen=True)
class _Way:
    worth: int
    free_ms: float  # When the cursor may leave its last place.
    stops: tuple[Stop, ...]
    arrivals: tuple[float, ...]


def best_round(
    stops: Sequence[Stop],
    start_ms: float,
    start: complex,
    time_for: Callable[[float], float],
) -> list[tuple[float, Stop]]:
    """The stops worth most that one cursor can reach, each with its arrival.

    `time_for` tells how long a move over so many pixels takes.
    """
    ways = [_Way(0, start_ms, (), ())]
    for stop in sorted(stops, key=lambda stop: stop.until_ms):
        longer = []
        for way in ways:
            here = way.stops[-1].spot if way.stops else start
            ready_ms = way.free_ms + time_for(abs(stop.spot - here))
            if ready_ms > stop.until_ms:
                continue
            arrival_ms = max(ready_ms, stop.from_ms)
            longer.append(
                _Way(
                    way.worth + stop.worth,
                    arrival_ms,
                    (*way.stops, stop),
                    (*way.arrivals, arrival_ms),
                )
            )
        # Those worth most come first, and of these the ones that are ahead.
        ways = sorted([*ways, *longer], key=lambda w: (-w.worth, w.free_ms))
        ways = ways[:MOST_WAYS]
    return list(zip(ways[0].arrivals, ways[0].stops, strict=True))
