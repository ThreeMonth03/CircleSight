"""The finished games of an exam on disk, so that a stopped one can go on.

A paper of whole songs takes hours, and the computer may be needed or turned
off meanwhile. Every line of the file is one game; the first one tells which
exam it belongs to, so that answers of another player are never mixed in.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator
from hashlib import sha256
from pathlib import Path


def fingerprint(path: Path | None) -> str | None:
    """Tells whether a model is still the same one."""
    return sha256(path.read_bytes()).hexdigest() if path else None


class Answers:
    """What has been played of one exam, by the place on the paper."""

    def __init__(self, path: Path, exam: dict):
        self._path = path
        self._exam = json.loads(json.dumps(exam, default=str))
        self._done = self._read()

    def _read(self) -> dict[int, dict]:
        if not self._path.exists():
            return {}
        lines = []
        for line in self._path.read_text().splitlines():
            try:
                lines.append(json.loads(line))
            except json.JSONDecodeError:  # Turned off while writing it.
                break
        if not lines or lines[0] != self._exam:
            return {}
        return {line["place"]: line["result"] for line in lines[1:]}

    def _write(self) -> None:
        """Start the file again: another exam, or a broken last line."""
        lines = [
            self._exam,
            *({"place": k, "result": v} for k, v in self._done.items()),
        ]
        self._path.write_text("".join(json.dumps(x) + "\n" for x in lines))

    def complete[Case](
        self, cases: Iterable[Case], sit: Callable[[list[Case]], Iterator]
    ) -> Iterator[dict]:
        """All results in the order of the paper; `sit` plays the open ones."""
        self._write()
        cases = list(cases)
        still_open = [c for k, c in enumerate(cases) if k not in self._done]
        played = sit(still_open) if still_open else iter(())
        for place in range(len(cases)):
            if place not in self._done:
                self._done[place] = next(played)
                with self._path.open("a") as file:
                    line = {"place": place, "result": self._done[place]}
                    file.write(json.dumps(line) + "\n")
            yield self._done[place]
