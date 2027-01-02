"""A teacher that knows the chart and shows how it would go on from here.

Its hands are the written rules of `control`, which hardly fail when they know
everything. At every picture it starts from wherever the player got to, so it
also shows how to recover from a mistake.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, replace
from math import inf

import numpy as np

from osu_vision.control.ball import Ball
from osu_vision.control.command import Command
from osu_vision.control.controller import Controller, Press, Timing
from osu_vision.control.motion import UNHURRIED, Motion
from osu_vision.datasets.beatmap import SLIDER, SPINNER, HitObject
from osu_vision.datasets.style import Style
from osu_vision.learned.answer import APART_MS, BESIDE_PX
from osu_vision.learned.journal import CENTRE, Journal, Pressed
from osu_vision.perception.tracker import Track
from osu_vision.simulation.game import TAIL_EARLY_MS, WAITING, Game
from osu_vision.simulation.session import CLOCK_MS, Moment
from osu_vision.training.round import DOT, END, HEAD, Stop, best_round
from osu_vision.training.route import STEP_MS, easy_way

# A late press is better than none. When several are overdue, they come no
# closer to each other than the player can carry them out.
HANDS = Timing(late_ms=60.0, apart_ms=APART_MS)
AHEAD_MS, BEHIND_MS = 2500.0, 3000.0  # The notes that it looks at.
MOST_NOTES = 60  # Of those still to be played.
OVERDUE_MS = 100.0  # From then on a note is lost.
TOO_EARLY_MS = 400.0  # A press does nothing to a note this far away.
LIT_SHARE = 0.5  # Of a circle outside the light that still can be read.
LEAST_ALPHA = 0.05
FASTEST_SHARE = 0.5  # Of the speed without a hurry, to follow a ball.
# A cursor in the middle covers the dot that is all of a spinner with Hidden.
# So until a note there is due so soon, it waits beside it.
GOES_IN_MS, WAITS_PX = 250.0, BESIDE_PX + 2
SPARED = 1.2  # A key goes down again only so many radii from a note to come.
# With several sliders at once: how far ahead it plans, how close to a place
# is close enough in radii, and how long before a slider ends it is there.
ROUND_MS, CLOSE, BEFORE_END_MS = 1500.0, 0.4, 2.0
# How often the hands get one note ahead, for each picture of a fast run, for
# how long, and what a fast run is.
SLIP_CHANCE, SLIP_MS, SLIP_GAP_MS = 0.01, (100.0, 800.0), (30.0, 160.0)


@dataclass
class _Note(Track):
    """A note of the chart in place of one that was seen."""

    index: int = -1


class _KnownBall(Ball):
    """A slider of the chart in place of one that was seen.

    It does not say where the ball is, but where the cursor should be.
    """

    def __init__(self, slider: HitObject, style: Style, radius: float):
        start = complex(*style.to_pixels((slider.x, slider.y)))
        super().__init__(slider.start_ms + CLOCK_MS, start)
        lasts_ms = max(1.0, slider.end_ms - slider.start_ms)
        steps = max(1, math.ceil(lasts_ms / STEP_MS))
        # Every check lies on a step, or the ball would be elsewhere there.
        times = np.linspace(slider.start_ms, slider.end_ms, steps + 1)
        times = np.union1d(times, slider.checks_ms)
        places = np.array([slider.position_at(at) for at in times])
        points = np.asarray(style.to_pixels(places), np.float64)
        self._times = times + CLOCK_MS
        self._way = easy_way(
            points[:, 0] + 1j * points[:, 1],
            np.searchsorted(times, slider.checks_ms).tolist(),
            radius,
            FASTEST_SHARE * UNHURRIED.speed_px_ms * STEP_MS,
        )
        self.visible = True
        self.seen_ms = self.end_ms - HANDS.ball_return_ms

    @property
    def end_ms(self) -> float:
        return float(self._times[-1])

    def at(self, moment_ms: float, trailing: float = 0.0) -> complex:
        """The way is a lazy one already, so nothing trails behind it."""
        return complex(np.interp(moment_ms, self._times, self._way))


class _Round(Ball):
    """Several sliders at once, as the places to be at one after the other."""

    def __init__(
        self, start_ms: float, spot: complex, visits: list[tuple[float, Stop]]
    ):
        super().__init__(start_ms, spot)
        self._visits = visits
        self.visible = True

    def next(self, now_ms: float) -> tuple[float, Stop] | None:
        """When to be where. The last place counts until its time is over."""
        return next((v for v in self._visits if v[0] > now_ms), None)


class Teacher(Controller):
    """Call `take_up` at every picture, then `show` or `rehearsal`."""

    def __init__(self, game: Game, flashlight: bool = False):
        super().__init__(HANDS, sweeps=flashlight)
        self._game = game
        # With Flashlight it may use only what the light has shown so far.
        # What nobody can see, nobody can learn.
        self._lit: set[int] | None = set() if flashlight else None
        style, radius = game.style, game.chart.radius * game.style.scale
        self._radius = radius
        self._known: dict[int, _KnownBall] = {}  # Followed before.
        self._stops: dict[int, list[Stop]] = {}  # Of these too.
        self._running: list[int] = []  # The sliders that go on.
        self._notes = {}
        for index, obj in enumerate(game.chart.objects):
            if obj.kind == SPINNER:
                continue
            x, y = style.to_pixels((obj.x, obj.y))
            self._notes[index] = _Note(
                float(x),
                float(y),
                radius,
                hit_ms=obj.start_ms + CLOCK_MS,
                slider_votes=float(obj.kind == SLIDER),
                index=index,
            )
        self._coming = list(self._notes.values())

    def take_up(self, moment: Moment, begin_ms: int, journal: Journal) -> None:
        """Be where the hands of the player will be at `begin_ms`."""
        near = self._look(moment, begin_ms)
        sent = [
            press
            for press in journal.presses
            if press.at_ms >= moment.now_ms + CLOCK_MS
        ]
        self._foresee(near, sent)
        self._queue = [
            note
            for note in near
            if not note.done and begin_ms - note.due_ms < OVERDUE_MS
        ]
        self._standing, self._last_ms = None, float(begin_ms) - 1
        self._be_the_hands(journal)
        self._take_up_holds(begin_ms - CLOCK_MS)

    def show(self, begin_ms: int, length: int) -> list[Command]:
        """What it would do from there on."""
        twin = self.rehearsal()
        return [
            twin.command(float(tick))
            for tick in range(begin_ms, begin_ms + length)
        ]

    def _follow_ball(self, ball, now_ms, elapsed):
        """A key that went up goes down again, or the rest would be lost.

        That happens when no plan arrives in time on a busy computer.
        """
        if isinstance(ball, _Round):
            self._go_round(ball, now_ms, elapsed)
        else:
            super()._follow_ball(ball, now_ms, elapsed)
        self._holding = self._holding or self._hits_nothing(now_ms)

    def _held_ball(self, now_ms, due) -> Ball | None:
        if not isinstance(self._ball, _Round):
            return super()._held_ball(now_ms, due)
        # The notes to come are part of a round, so nothing calls it away.
        if self._ball.next(now_ms) is None:
            self._ball = None
        return self._ball

    def _go_round(self, ball: _Round, now_ms: float, elapsed: float) -> None:
        """Go to the next place at once, and wait there."""
        coming = ball.next(now_ms)
        if coming is None:
            return
        at_ms, stop = coming
        if stop.worth == HEAD and self._queue:
            self._approach(now_ms, elapsed)
            return
        arrive = max(at_ms - self.timing.settle_ms - now_ms, 0.0)
        arrive = min(arrive, self.timing.travel_ms)
        self.motion.step(stop.spot, elapsed, arrive)

    def _approach(self, now_ms, elapsed):
        spot = complex(self._queue[0].x, self._queue[0].y)
        left = self._due(0, now_ms) - GOES_IN_MS
        if left <= 0 or self._running or abs(spot - CENTRE) >= BESIDE_PX:
            super()._approach(now_ms, elapsed)
            return
        arrive = min(left, self.timing.travel_ms)
        self.motion.step(self._beside_the_middle(), elapsed, arrive)

    def _rest(self, elapsed: float) -> None:
        if abs(self.motion.position - CENTRE) >= BESIDE_PX:
            super()._rest(elapsed)
            return
        self.motion.step(self._beside_the_middle(), elapsed, 60)

    def _beside_the_middle(self) -> complex:
        """The closest place from where the dot of a spinner can be seen."""
        away = self.motion.position - CENTRE
        direction = away / abs(away) if away else 1
        return CENTRE + WAITS_PX * direction

    def _hits_nothing(self, now_ms: float) -> bool:
        """Whether a press here and now would spoil no note."""
        here = self.motion.position
        return all(
            note.due_ms - now_ms > TOO_EARLY_MS
            or abs(complex(note.x, note.y) - here) > SPARED * self._radius
            for note in self._queue
        )

    def one_ahead(self, begin_ms: int) -> Controller | None:
        """Hands that press every note of a run when the last one is due."""
        twin, early = self.rehearsal(), 0
        for note in twin._queue:
            if not isinstance(note, _Note):
                continue
            before = self._notes.get(note.index - 1)
            gap_ms = note.due_ms - before.due_ms if before else inf
            if not SLIP_GAP_MS[0] <= gap_ms <= SLIP_GAP_MS[1]:
                break
            if note.due_ms - gap_ms >= begin_ms:
                note.nudge_ms = -gap_ms
                early += 1
        return twin if early else None

    def _look(self, moment: Moment, begin_ms: int) -> list[_Note]:
        """The notes around now, with what the game says about them."""
        for note in self._coming:
            waiting = self._game.results[note.index] == WAITING
            note.done_ms = None if waiting else note.due_ms
        self._coming = [
            note
            for note in self._coming
            if not note.done or note.due_ms > begin_ms - BEHIND_MS
        ]
        # What is done must not count: three seconds of a fast stream hold
        # more notes than it looks at, and it would see none ahead.
        near = [
            note
            for note in self._coming
            if not note.done and note.due_ms < begin_ms + AHEAD_MS
        ][:MOST_NOTES]
        if self._lit is None:
            return near
        self._lit |= {n.index for n in near if self._shines_on(n, moment)}
        return [note for note in near if note.index in self._lit]

    def _shines_on(self, note: _Note, moment: Moment) -> bool:
        game = self._game
        left = note.due_ms - CLOCK_MS - moment.now_ms
        if not 0 < left < game.chart.preempt_ms or game.light is None:
            return False
        if game.style.alpha_of(left, game.style.hidden) <= LEAST_ALPHA:
            return False
        away = abs(complex(note.x, note.y) - complex(*game.light))
        reach = game.light_radius * game.style.scale
        return away < reach + LIT_SHARE * self._radius

    def _foresee(self, near: list[_Note], sent: Iterable[Pressed]) -> None:
        """Presses on their way will hit, though the game knows nothing yet."""
        for press in sent:
            for note in near:
                soon = note.due_ms - press.at_ms < TOO_EARLY_MS
                away = abs(complex(note.x, note.y) - press.spot)
                if not note.done and soon and away < self._radius:
                    note.done_ms = press.at_ms
                    break

    def _be_the_hands(self, journal: Journal) -> None:
        motion = self.motion
        motion.position, motion.velocity, motion.acceleration = (
            journal.motion()
        )
        self._press_count, self._holding = journal.count, journal.held
        self.presses = []
        if journal.presses:
            at_ms, spot = journal.presses[-1].at_ms, journal.presses[-1].spot
            self.presses = [Press(at_ms, spot.real, spot.imag, False)]

    def _take_up_holds(self, now_ms: float) -> None:
        """The slider or spinner that is going on."""
        self._running, self._spinning_until = [], -inf
        for index, obj in self._game.lasting(now_ms):
            if obj.kind == SPINNER:
                self._spinning_until = obj.end_ms + CLOCK_MS
            elif self._notes[index].done:
                self._running.append(index)
        self._keep_up(now_ms + CLOCK_MS)

    def _begin_ball(self, track: Track, start_ms: float) -> None:
        if track.is_slider and isinstance(track, _Note):
            self._running = [*self._running, track.index]
        self._keep_up(start_ms)

    def _keep_up(self, now_ms: float) -> None:
        """Follow the slider that goes on, or serve all of them in turn."""
        self._running = [
            index
            for index in self._running
            if self._slider(index).end_ms + CLOCK_MS > now_ms
        ]
        if len(self._running) > 1:
            self._ball = self._round(now_ms)
        elif self._running:
            index = self._running[0]
            if index not in self._known:
                self._known[index] = _KnownBall(
                    self._slider(index), self._game.style, self._radius
                )
            self._ball = self._known[index]
        else:
            self._ball = None

    def _slider(self, index: int) -> HitObject:
        return self._game.chart.objects[index]

    def _round(self, now_ms: float) -> _Round:
        stops = [
            Stop(note.due_ms, note.due_ms, complex(note.x, note.y), HEAD)
            for note in self._queue
        ]
        for index in self._running:
            if index not in self._stops:
                self._stops[index] = self._stops_of(self._slider(index))
            stops += self._stops[index]
        near = [s for s in stops if 0 < s.until_ms - now_ms < ROUND_MS]
        here = self.motion.position
        visits = best_round(near, now_ms, here, self._time_for)
        return _Round(now_ms, here, visits)

    def _stops_of(self, slider: HitObject) -> list[Stop]:
        def place(at_ms: float) -> complex:
            spot = slider.position_at(at_ms)
            return complex(*self._game.style.to_pixels(spot))

        stops = [
            Stop(at + CLOCK_MS, at + CLOCK_MS, place(at), DOT)
            for at in slider.checks_ms
        ]
        last_ms, end = slider.end_ms - BEFORE_END_MS, place(slider.end_ms)
        first_ms = last_ms  # From when the ball is near its end for good.
        while (
            first_ms > max(slider.start_ms, slider.end_ms - TAIL_EARLY_MS + 1)
            and abs(place(first_ms - 1) - end) < CLOSE * self._radius
        ):
            first_ms -= 1
        return [
            *stops,
            Stop(first_ms + CLOCK_MS, last_ms + CLOCK_MS, end, END),
        ]

    def _time_for(self, distance: float) -> float:
        away = max(0.0, distance - CLOSE * self._radius)
        return Motion(0j).time_to(complex(away))


class Slip:
    """Now and then the hands get one note ahead in a fast run.

    Every note is then pressed when the one before it is due. Players did so
    to the end of a run, as each press still hit something. They read the
    right times all along, but had never seen how to get back into time.
    """

    def __init__(self, rng: np.random.Generator):
        self._rng, self._until_ms = rng, -inf

    def carry_out(
        self, teacher: Teacher, begin_ms: int, length: int
    ) -> list[Command] | None:
        """What the hands do while they are ahead, or None: they are not."""
        ahead = teacher.one_ahead(begin_ms)
        if ahead is None:
            self._until_ms = -inf  # The run is over.
            return None
        if begin_ms >= self._until_ms:
            if self._rng.random() >= SLIP_CHANCE:
                return None
            self._until_ms = begin_ms + self._rng.uniform(*SLIP_MS)
        return [
            ahead.command(float(tick))
            for tick in range(begin_ms, begin_ms + length)
        ]


@dataclass(frozen=True)
class Shake:
    """How unsteady the hands are: chances for each plan or note."""

    kick: float = 0.03
    kick_px_ms: float = 0.5
    wander_px: float = 0.15  # Added to the error of the aim per millisecond.
    calming: float = 0.995  # What is left of it a millisecond later.
    late: float = 0.3
    late_ms: float = 9.0
    dropped: float = 0.02
    dropped_ms: float = 60.0
    extra: float = 0.003  # A press that nobody asked for.


class UnsteadyHands:
    """Carry out what the teacher shows, but badly.

    A player that only ever saw perfect play would not know what to do after
    its first mistake.
    """

    def __init__(self, shake: Shake, rng: np.random.Generator):
        self._shake, self._rng = shake, rng
        self._off = 0j  # The error of the aim.
        self._shift_ms: dict[int, float] = {}  # Of every note's press.

    def carry_out(
        self, teacher: Teacher, begin_ms: int, length: int
    ) -> list[Command]:
        twin, rng, shake = teacher.rehearsal(), self._rng, self._shake
        for note in twin._queue:
            shift = self._shift_of(note)
            if note.due_ms + shift >= begin_ms:
                note.nudge_ms = shift
        if rng.random() < shake.kick:
            kick = rng.normal(0, shake.kick_px_ms, 2)
            twin.motion.velocity += complex(*kick)
        commands = [
            twin.command(float(tick))
            for tick in range(begin_ms, begin_ms + length)
        ]
        commands = self._wander(commands)
        if rng.random() < shake.extra and commands[0].press == (
            commands[-1].press
        ):
            commands = self._press_more(commands)
        return commands

    def _shift_of(self, note: Track) -> float:
        key, rng, shake = round(note.due_ms), self._rng, self._shake
        if key not in self._shift_ms:
            shift = 0.0
            if rng.random() < shake.dropped:
                shift = shake.dropped_ms
            elif rng.random() < shake.late:
                shift = float(rng.normal(0, shake.late_ms))
            self._shift_ms[key] = shift
        return self._shift_ms[key]

    def _wander(self, commands: list[Command]) -> list[Command]:
        """The hand is where it is; from there the aim slowly drifts."""
        start, moved = self._off, []
        steps = self._rng.normal(0, self._shake.wander_px, (len(commands), 2))
        for command, step in zip(commands, steps, strict=True):
            self._off = self._off * self._shake.calming + complex(*step)
            off = self._off - start
            moved.append(
                replace(
                    command, x=command.x + off.real, y=command.y + off.imag
                )
            )
        return moved

    def _press_more(self, commands: list[Command]) -> list[Command]:
        first = int(self._rng.integers(0, 30))
        return [
            replace(command, press=command.press + 1, pressed=True)
            if tick >= first
            else command
            for tick, command in enumerate(commands)
        ]
