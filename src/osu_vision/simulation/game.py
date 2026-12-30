"""A SIMULATED game that reacts to the player. It is not osu!.

It draws what the policy would see, judges its key presses with osu!'s hit
windows and note lock, and removes only the notes that were really hit. Use it
to compare policies; only a real run can show real scores.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from osu_vision.control.command import Command
from osu_vision.datasets import drawing
from osu_vision.datasets.beatmap import SLIDER, SPINNER, Chart, HitObject
from osu_vision.datasets.interface import Interface
from osu_vision.datasets.scene import Painter, Play, Timeline
from osu_vision.datasets.style import OSU_CENTRE, Style
from osu_vision.datasets.verdicts import GREAT, MEH, MISS, OK
from osu_vision.frame import CENTRE_X, CENTRE_Y
from osu_vision.simulation.health import Health

CENTRE = np.array([CENTRE_X, CENTRE_Y])
WAITING = -1  # Not judged yet.
TOO_EARLY_MS = 400.0  # A press before this is ignored, not a miss.
TAIL, CHECK = 150, 30  # What a kept slider end adds, and a dot or a turn.
FOLLOW_RADII = 2.4
TAIL_EARLY_MS = 36.0  # Letting go this long before the end is fine.
LAST_LOOK_MS = 1.0  # The game looks once more when a slider has ended.
# FL: the light gets smaller at a combo of 100 and of 200.
LIGHT_RADII = {0: 125.0, 100: 101.6, 200: 78.1}
# The game scales the cursor with the circles, if its player wants that. At
# this radius, in osu! pixels, the cursor has its usual size.
USUAL_CURSOR_AT = 64 / 1.8
LIGHT_PER_MS = 0.0166  # Share of the way to the cursor the light covers.
WINDOWS = (80, 6, GREAT), (140, 8, OK), (200, 10, MEH)  # At OD 0; per OD.
TURNS_PER_MINUTE = 90, 150, 225  # What a spinner asks for at OD 0, 5, 10.
# The share of these turns from which on a spinner is worth this much.
TURNED = (1.0, GREAT), (0.9, OK), (0.75, MEH)


@dataclass
class _Hold:
    """How well one slider or spinner was kept."""

    asked_ms: float = 0.0
    kept_ms: float = 0.0
    tail_kept: bool = False
    turns: int = 0  # Whole ones, in either direction.
    angle: float = 0.0  # Since the last whole turn, in turns.
    farthest: float = 0.0  # The largest of these angles.
    checked: int = 0  # Dots and turns of a slider that are behind the ball.
    checks_kept: int = 0

    def turn(self, step: float) -> None:
        """As in lazer: turning back does not count a second time."""
        self.angle += step
        self.farthest = max(self.farthest, abs(self.angle))
        if abs(self.angle) >= 1:
            self.turns += 1
            self.angle -= np.sign(self.angle)
            self.farthest = abs(self.angle)


class Game:
    def __init__(
        self,
        chart: Chart,
        style: Style,
        rng: np.random.Generator,
        flashlight: bool = False,
    ):
        self.chart, self.style = chart, style
        self.light = CENTRE.copy() if flashlight else None
        self.timeline, self.interface = Timeline(chart), Interface(rng)
        self.play = Play(self.timeline)
        self.play.gone_ms[:] = np.inf
        self.play.followed = set()
        self.play.lost_ends[:] = True  # Until they are kept.
        count = len(chart.objects)
        self.results = np.full(count, WAITING)
        self.errors = np.full(count, np.nan)
        self.empty_presses = 0
        self.holds: dict[int, _Hold] = {}
        self._next = 0  # Everything before this one is judged.
        self._last: Command | None = None
        self._last_ms = -np.inf
        self._angle = 0.0
        difficulty, speed = chart.overall_difficulty, chart.clock_rate
        # As in lazer: whole milliseconds, less half of one.
        self._windows = tuple(
            ((np.floor(widest - step * difficulty) - 0.5) / speed, result)
            for widest, step, result in WINDOWS
        )
        self.health, self.combo, self.longest = Health(chart), 0, 0
        self._checks = [
            obj.checks_ms if obj.kind == SLIDER else []
            for obj in chart.objects
        ]
        for index, obj in enumerate(chart.objects):
            if obj.kind == SPINNER:
                self.results[index] = GREAT  # Until it ends; see `_spun`.

    def frame(self, now: float) -> np.ndarray:
        image = Painter(self.timeline, now, self.style, self.play).paint()
        if self.light is not None:
            radius = self.light_radius * self.style.scale
            dimmed = self.play.follows(self.timeline.going_on(now))
            drawing.spotlight(image, self.light, radius, dimmed)
        self.interface.draw(image)
        if self._last is not None:
            point = np.array([self._last.x, self._last.y])
            size = self.chart.radius / USUAL_CURSOR_AT
            drawing.cursor(image, point, self._trail(point), size)
        return self.interface.finish(image)

    def lasting(self, now: float) -> list[tuple[int, HitObject]]:
        """The sliders and spinners that go on at this moment."""
        return [(s.index, s.obj) for s in self.timeline.going_on(now)]

    @property
    def light_radius(self) -> float:
        return next(
            radius
            for combo, radius in reversed(LIGHT_RADII.items())
            if self.combo >= combo
        )

    def _trail(self, point) -> np.ndarray:
        previous = getattr(self, "_drawn", point)
        self._drawn = point
        return previous

    def act(self, now: float, command: Command) -> None:
        """Advance to `now` with the player's cursor and keys."""
        last = self._last
        pressed = command.pressed and (
            last is None or not last.pressed or last.key != command.key
        )
        spot = self.style.to_osu((command.x, command.y))
        self.health.drain(self._last_ms, now)
        self._expire(now)
        if pressed:
            self._press(now, spot)
        elapsed = min(now - self._last_ms, 20.0)
        if self.light is not None:
            gap = np.array([command.x, command.y]) - self.light
            self.light += gap * min(1.0, LIGHT_PER_MS * elapsed)
        self._keep(now, spot, command.pressed, elapsed)
        self._last, self._last_ms = command, now

    def _judge(self, index: int, now: float, result: int) -> None:
        self.results[index] = result
        self.play.gone_ms[index] = now
        self.play.results[index] = result
        self._count(bool(result))
        self.health.judged(index, result, now)

    def _count(self, kept: bool) -> None:
        self.combo = self.combo + 1 if kept else 0
        self.longest = max(self.longest, self.combo)

    def _expire(self, now: float) -> None:
        objects, last_window = self.chart.objects, self._windows[-1][0]
        while self._next < len(objects):
            obj, waiting = objects[self._next], self.results[self._next] < 0
            if obj.kind == SPINNER:
                if now <= obj.end_ms:
                    return
                result = self._spun(self._next)
                self.results[self._next] = result
                self._count(bool(result))
                self.health.judged(self._next, result, now)
            if waiting and now <= obj.start_ms + last_window:
                return
            if waiting:
                self._judge(self._next, now, MISS)
            self._next += 1

    def _target(self, now: float, spot) -> int | None:
        """The earliest unjudged note under the cursor."""
        for index in range(self._next, len(self.results)):
            obj = self.chart.objects[index]
            if obj.start_ms - now > self.chart.preempt_ms:
                return None
            inside = np.hypot(obj.x - spot[0], obj.y - spot[1])
            if self.results[index] == WAITING and inside < self.chart.radius:
                return index
        return None

    def _press(self, now: float, spot) -> None:
        index = self._target(now, spot)
        if index is None:
            self.empty_presses += 1
            return
        error = now - self.chart.objects[index].start_ms
        earlier = [
            i for i in range(self._next, index) if self.results[i] == WAITING
        ]
        locked = any(now < self.chart.objects[i].start_ms for i in earlier)
        if error < -TOO_EARLY_MS or locked:
            self.empty_presses += 1
            return
        for skipped in earlier:
            self._judge(skipped, now, MISS)
        result = next(
            (value for window, value in self._windows if abs(error) <= window),
            MISS,
        )
        self.errors[index] = error
        self._judge(index, now, result)
        obj = self.chart.objects[index]
        if result and obj.kind == SLIDER:
            # Pressed late, all that has passed counts, even the end, if the
            # cursor is in the large circle around the ball.
            self.play.followed.add(index)
            if now >= obj.end_ms and self._on_ball(index, now, spot):
                self._keep_tail(index, now)

    def _keep(self, now, spot, pressed: bool, elapsed: float) -> None:
        """Follow slider balls and turn spinners."""
        followed = self.play.followed
        for shown in self.timeline.near(now, 0.0):
            index, obj = shown.index, shown.obj
            last_ms = LAST_LOOK_MS if obj.kind == SLIDER else 0.0
            if not obj.start_ms < now < obj.end_ms + last_ms:
                continue
            hold = self.holds.setdefault(index, _Hold())
            hold.asked_ms += elapsed
            if obj.kind == SPINNER:
                step = self._turn(spot)
                hold.turn(step if pressed else 0.0)
                continue
            held = pressed and self._on_ball(index, now, spot)
            self._check(index, now, held)
            if not held:
                followed.discard(index)
                continue
            followed.add(index)
            hold.kept_ms += elapsed
            if now >= obj.end_ms - TAIL_EARLY_MS:
                self._keep_tail(index, now)

    def _keep_tail(self, index: int, now: float) -> None:
        hold = self.holds.setdefault(index, _Hold())
        if hold.tail_kept or self.results[index] == WAITING:
            return
        hold.tail_kept = True
        self.play.lost_ends[index] = False
        self._count(True)
        self.health.tail_kept(now)

    def _check(self, index: int, now: float, held: bool) -> None:
        """Judge the dots and turns that the ball has just passed.

        They wait for the head. Pressed late but on the ball, all that it
        has passed by then still count.
        """
        checks, hold = self._checks[index], self.holds[index]
        if self.results[index] == WAITING:
            return
        while hold.checked < len(checks) and checks[hold.checked] <= now:
            hold.checked += 1
            hold.checks_kept += held
            self._count(held)
            self.health.checked(held, now)

    def _spun(self, index: int) -> int:
        """What a spinner is worth after it ended."""
        obj, rate = self.chart.objects[index], self.chart.clock_rate
        difficulty = self.chart.overall_difficulty
        wanted = np.interp(difficulty, (0, 5, 10), TURNS_PER_MINUTE)
        minutes = (obj.end_ms - obj.start_ms) / 60_000 * rate
        asked = int(wanted * minutes + 1e-4)
        if not asked:
            return GREAT
        hold = self.holds.get(index, _Hold())
        # A turn counts for more while the song runs faster.
        share = (hold.turns + hold.farthest) * rate / asked
        return next((worth for least, worth in TURNED if share >= least), MISS)

    def _on_ball(self, index: int, now: float, spot) -> bool:
        """Around a ball that is followed already there is more room."""
        ball = self.chart.objects[index].position_at(now)
        reach = self.chart.radius
        reach *= FOLLOW_RADII if index in self.play.followed else 1.0
        return bool(np.hypot(*(ball - spot)) < reach)

    def _turn(self, spot) -> float:
        angle = float(np.arctan2(*(spot - OSU_CENTRE)[::-1]))
        step = (angle - self._angle + np.pi) % (2 * np.pi) - np.pi
        self._angle = angle
        return step / (2 * np.pi)

    def report(self) -> dict:
        """Judge what was played so far."""
        judged = range(self._next)
        results = self.results[judged]
        tails = [i for i in judged if self.chart.objects[i].kind == SLIDER]
        kept = sum(self.holds.get(i, _Hold()).tail_kept for i in tails)
        errors = self.errors[judged]
        errors = errors[np.isfinite(errors)]
        asked = sum(len(self._checks[i]) for i in tails)
        passed = sum(self.holds.get(i, _Hold()).checks_kept for i in tails)
        worth = results.sum() + TAIL * kept + CHECK * passed
        most = GREAT * len(results) + TAIL * len(tails) + CHECK * asked
        return {
            "notes": len(results),
            "accuracy": float(worth) / max(1, most),
            "tails_missed": len(tails) - kept,
            "checks": asked,
            "checks_missed": asked - passed,
            "combo": self.longest,
            "highest_combo": len(results) + len(tails) + asked,
            "great": int((results == GREAT).sum()),
            "ok": int((results == OK).sum()),
            "meh": int((results == MEH).sum()),
            "miss": int((results == MISS).sum()),
            "error_median_ms": float(np.median(errors)) if len(errors) else 0,
            "error_spread_ms": float(errors.std()) if len(errors) else 0,
            "empty_presses": self.empty_presses,
            "lowest_health": self.health.lowest,
            "failed_ms": self.health.failed_ms,
            **self._held(),
        }

    def _held(self) -> dict:
        sliders, spinners = [], []
        for index, hold in self.holds.items():
            if self.chart.objects[index].kind == SLIDER:
                sliders.append(hold.kept_ms / max(1.0, hold.asked_ms))
            else:
                spinners.append(self._spun(index) == GREAT)
        return {
            "sliders": len(sliders),
            "slider_held": float(np.mean(sliders)) if sliders else None,
            "sliders_dropped": int(sum(kept < 0.7 for kept in sliders)),
            "spinners": len(spinners),
            "spinners_cleared": int(sum(spinners)),
        }
