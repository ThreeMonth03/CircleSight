from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest

from osu_vision.datasets.beatmap import (
    CIRCLE,
    SLIDER,
    SPINNER,
    Chart,
    HitObject,
)
from osu_vision.datasets.clips import (
    NEW,
    WanderingCursor,
    buried_clips,
    covered_clips,
    sample_clips,
    stacked_clips,
)
from osu_vision.datasets.patterns import (
    BESIDE_PX,
    COIL_PX,
    FAMILIES,
    HARD,
    Writer,
    blanket,
    flights,
    practice_chart,
    whips,
    with_dots,
    with_doubles,
    with_spinner,
)
from osu_vision.datasets.stacking import (
    perhaps_unshifted,
    stack_heights,
    stacked,
)
from osu_vision.frame import APPROACH, BODY, HEAD, HEIGHT, HIDDEN, WIDTH


def gaps(family):
    chart = practice_chart(family, np.random.default_rng(3), 60, HARD)
    times = np.array([o.start_ms for o in chart.objects])
    places = np.array([(o.x, o.y) for o in chart.objects])
    steps = np.hypot(*np.diff(places, axis=0).T)
    return np.diff(times) / chart.beat_ms, steps


@pytest.mark.parametrize("family", FAMILIES)
def test_charts_are_playable_and_repeatable(family):
    first, second = (
        practice_chart(family, np.random.default_rng(8), 30) for _ in range(2)
    )
    assert [vars(o)["start_ms"] for o in first.objects] == [
        vars(o)["start_ms"] for o in second.objects
    ]
    for before, after in zip(first.objects, first.objects[1:], strict=False):
        # Only these have notes while a slider is still running.
        together = family in ("overlap", "flight")
        earliest = before.start_ms if together else before.end_ms
        assert after.start_ms >= earliest - 1e-6
        assert 0 <= after.x <= 512 and 0 <= after.y <= 384


def test_families_differ_the_way_their_names_say():
    jump_beats, jump_steps = gaps("jump")
    stream_beats, stream_steps = gaps("stream")
    assert np.median(jump_beats) >= 0.45
    assert np.median(stream_beats) == pytest.approx(0.25)
    assert np.median(jump_steps) > 3 * np.median(stream_steps)
    tech_beats, _ = gaps("tech")
    assert len(np.unique(tech_beats.round(2))) > len(
        np.unique(stream_beats.round(2))
    )


def test_the_next_note_of_a_chain_lies_where_the_ball_arrives():
    chart = practice_chart("chain", np.random.default_rng(4), 60)
    away = [
        np.hypot(*(np.array([after.x, after.y]) - before.position_at(1e9)))
        for before, after in zip(
            chart.objects, chart.objects[1:], strict=False
        )
        if before.kind == SLIDER
    ]
    assert np.mean(np.array(away) < max(BESIDE_PX, 2 * COIL_PX[1])) > 0.7


def test_short_sliders_of_a_chain_leave_as_long_a_rest_as_real_ones():
    """A quarter of a beat, then three: the next note comes up meanwhile."""
    chart = practice_chart("chain", np.random.default_rng(4), 200)
    rests = {
        round((after.start_ms - slider.end_ms) / lasts)
        for slider, after in pairwise(chart.objects)
        if slider.kind == SLIDER
        and (lasts := slider.end_ms - slider.start_ms) < 150
    }
    assert {1, 2, 3} <= rests


def test_whips_stay_or_creep_and_are_too_fast_to_follow():
    creeps = []
    for seed in range(12):
        w = Writer(np.random.default_rng(seed), HARD)
        whips(w)
        heads = np.array([(slider.x, slider.y) for slider in w.objects])
        assert len(heads) >= 4
        creeps.append(np.hypot(*np.diff(heads, axis=0).T).max())
        for slider, after in pairwise(w.objects):
            assert slider.end_ms <= after.start_ms
            far = np.hypot(*(slider.path - slider.path[0]).T).max()
            assert far > 80
    assert min(creeps) < 0.1 and 2 < max(creeps) < 13


def test_flights_leave_the_screen_while_the_next_ones_begin():
    w = Writer(np.random.default_rng(3), HARD)
    flights(w)
    starts = np.array([slider.start_ms for slider in w.objects])
    ends = np.array([slider.end_ms for slider in w.objects])
    assert ((starts[:, None] >= starts) & (starts[:, None] < ends)).sum() > 15
    for slider, after in pairwise(w.objects):
        assert np.hypot(*(slider.path[-1] - slider.path[0])) > 1000
        assert np.hypot(after.x - slider.x, after.y - slider.y) < 70
    assert w.now >= ends.max()


def test_a_pile_stays_on_one_spot_without_the_usual_shift():
    chart = practice_chart("pile", np.random.default_rng(4), 40)
    _, before = gaps("pile")
    assert np.median(before) < 3
    assert stacked(chart).objects == chart.objects


def test_a_pair_is_two_notes_on_one_spot_and_then_a_rest():
    chart = practice_chart(
        "pair", np.random.default_rng(3), 20, replace(HARD, bpm=(750, 750))
    )
    times = np.array([o.start_ms for o in chart.objects if o.kind == CIRCLE])
    waits = np.diff(times)
    assert waits[::2] == pytest.approx(20.0)
    assert (waits[1::2] >= 200).all()


def test_an_uneven_pile_changes_its_rhythm_on_one_spot():
    beats, steps = gaps("uneven pile")
    within = beats[steps < 3]
    changed = np.abs(np.diff(within) / within[:-1]) > 0.02
    assert 0.1 < changed.mean() < 0.7


def test_a_heap_is_made_of_short_sliders_that_lie_on_each_other():
    chart = practice_chart("heap", np.random.default_rng(3), 60)
    sliders = [o for o in chart.objects if o.kind == SLIDER]
    assert len(sliders) > 0.4 * len(chart.objects)
    assert np.median([o.end_ms - o.start_ms for o in sliders]) < 120
    _, steps = gaps("heap")
    assert 8 < np.median(steps) < 60


def test_a_slider_pile_is_many_short_sliders_almost_on_one_spot():
    chart = practice_chart("slider pile", np.random.default_rng(3), 60)
    sliders = [o for o in chart.objects if o.kind == SLIDER]
    assert len(sliders) > 0.6 * len(chart.objects)
    beats, steps = gaps("slider pile")
    assert np.median(beats) == pytest.approx(0.25)
    assert np.median(steps) < 8


def test_overlapping_sliders_run_together_and_stay_on_the_field():
    chart = practice_chart("overlap", np.random.default_rng(3), 120)
    sliders = [o for o in chart.objects if o.kind == SLIDER]
    others = [
        sum(s.start_ms <= o.start_ms < s.end_ms for s in sliders if s is not o)
        for o in chart.objects
    ]
    assert np.mean(np.array(others) > 0) > 0.4
    assert max(others) >= 5
    starts = [o.start_ms for o in chart.objects]
    assert starts == sorted(starts)
    paths = np.concatenate([o.path for o in sliders])
    # A few of a blanket stick out a little, as they do in real maps.
    assert (paths > -64).all() and (paths < (576, 448)).all()


def test_notes_come_below_a_blanket_of_long_sliders(monkeypatch):
    """Their heads lie on the bodies of sliders that began before."""
    monkeypatch.setitem(FAMILIES, "overlap", {blanket: 1.0})
    chart = practice_chart("overlap", np.random.default_rng(3), 60)
    covered = []
    for number, note in enumerate(chart.objects):
        above = [
            np.hypot(*(o.path - (note.x, note.y)).T).min()
            for o in chart.objects[:number]
            if o.kind == SLIDER and o.end_ms > note.start_ms
        ]
        covered.append(min(above, default=np.inf) < 25)
    assert np.mean(covered) > 0.5


def test_some_practised_charts_do_not_shift_their_stacks():
    chart = practice_chart("stack", np.random.default_rng(4), 10)
    rng = np.random.default_rng(1)
    drawn = [perhaps_unshifted(chart, rng) for _ in range(200)]
    exact = [stacked(one).objects == chart.objects for one in drawn]
    assert 0 < np.mean(exact) < 0.5


def test_extreme_sliders_are_very_long_or_very_fast():
    chart = practice_chart("extreme slider", np.random.default_rng(3), 120)
    sliders = [o for o in chart.objects if o.path is not None]
    lasting = np.array([o.end_ms - o.start_ms for o in sliders])
    lengths = [np.hypot(*np.diff(o.path, axis=0).T).sum() for o in sliders]
    slides = np.array([o.slides for o in sliders])
    fast = np.array(lengths) * slides / lasting > 1.1  # osu! pixels per ms
    assert 0.2 < fast.mean() < 0.8
    assert lasting[~fast].min() > 1000


def test_mazes_turn_at_right_angles_and_lie_close_to_themselves():
    chart = practice_chart("maze", np.random.default_rng(3), 120)
    mazes = [o for o in chart.objects if o.path is not None]
    assert len(mazes) > 10
    lengths = []
    for maze in mazes:
        assert maze.path.min() >= 0
        assert (maze.path <= (512, 384)).all()
        steps = np.abs(np.diff(maze.path, axis=0))
        # Every step but those around a corner goes along one axis.
        assert ((steps > 0.01).all(axis=1)).mean() < 0.2
        lengths.append(np.hypot(*steps.T).sum())
        assert maze.dots_ms
    assert np.median(lengths) > 1000


def chart_of(*objects):
    return Chart("t", 4, 9, 8, list(objects))


def test_stacked_circles_fan_out_from_the_last_one():
    notes = [HitObject(CIRCLE, 100, 100, t, t) for t in (0, 100, 200)]
    chart = chart_of(*notes, HitObject(CIRCLE, 300, 300, 300, 300))
    assert stack_heights(chart) == [2, 1, 0, 0]
    shifts = [100 - o.x for o in stacked(chart).objects[:3]]
    assert shifts == pytest.approx([2 * 3.648, 3.648, 0])


def test_notes_on_a_slider_end_go_below_it():
    path = np.linspace([100, 100], [200, 100], 26).astype(np.float32)
    slider = HitObject(SLIDER, 100, 100, 0, 200, path=path)
    circle = HitObject(CIRCLE, 200, 100, 300, 300)
    assert stack_heights(chart_of(slider, circle)) == [0, -1]


def test_notes_far_apart_in_time_do_not_stack():
    notes = [HitObject(CIRCLE, 100, 100, t, t) for t in (0, 2000)]
    assert stack_heights(chart_of(*notes)) == [0, 0]


def test_practice_shows_cursors_of_many_sizes():
    rng, nowhere = np.random.default_rng(2), np.empty((0, 2))
    sizes = []
    for _ in range(60):
        cursor = WanderingCursor(rng, nowhere)
        cursor.point = np.array([WIDTH, HEIGHT]) / 2
        image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        cursor.draw(image, 0.0)
        if cursor.visible:
            rows = np.flatnonzero(image.max((1, 2)) > 128)
            sizes.append(rows[-1] - rows[0] + 1)
    assert min(sizes) < 0.5 * np.median(sizes)
    assert max(sizes) > 1.3 * np.median(sizes)


def test_clips_join_three_frames_and_mostly_show_targets():
    clips = list(sample_clips([], 400, np.random.default_rng(1)))
    assert {clip.pixels.shape for clip in clips} == {(HEIGHT, WIDTH, 9)}
    with_targets = [(c.labels.target[HEAD] == 1).any() for c in clips]
    assert np.mean(with_targets) > 0.6
    moved = [
        not np.array_equal(clip.pixels[..., :3], clip.pixels[..., 6:])
        for clip in clips
    ]
    assert np.mean(moved) > 0.8


def test_a_spinner_takes_the_place_of_the_notes_there():
    rng = np.random.default_rng(3)
    for _ in range(20):
        chart = with_spinner(practice_chart("stream", rng, 8), rng)
        times = [obj.start_ms for obj in chart.objects]
        assert times == sorted(times)
        spinner = next(obj for obj in chart.objects if obj.kind == SPINNER)
        others = [obj for obj in chart.objects if obj.kind != SPINNER]
        assert all(
            obj.end_ms < spinner.start_ms or obj.start_ms > spinner.end_ms
            for obj in others
        )


def test_the_note_beside_a_spinner_often_lies_in_the_middle():
    """There the cursor covers all that Hidden leaves of the spinner."""
    rng, before, after = np.random.default_rng(3), [], []
    for _ in range(60):
        chart = with_spinner(practice_chart("stream", rng, 8), rng)
        for one, other in pairwise(chart.objects):
            if other.kind == SPINNER:
                before.append(np.hypot(one.x - 256, one.y - 192))
            elif one.kind == SPINNER:
                after.append(np.hypot(other.x - 256, other.y - 192))
    for away in (before, after):
        assert 0.2 < np.mean(np.array(away) < 45) < 0.6


def test_double_taps_come_up_among_the_notes_that_were_there():
    rng, apart = np.random.default_rng(3), []
    for _ in range(40):
        before = practice_chart("mixed", rng, 8)
        chart = with_doubles(before, rng)
        kept = {id(obj) for obj in before.objects}
        assert kept <= {id(obj) for obj in chart.objects}
        times = [obj.start_ms for obj in chart.objects]
        assert times == sorted(times)
        for first, second in pairwise(chart.objects):
            if id(second) not in kept:
                assert 1 <= second.start_ms - first.start_ms <= 35
                far = np.hypot(second.x - first.x, second.y - first.y)
                apart.append(far / chart.radius)
    assert len(apart) > 100
    assert max(apart) <= 3.001
    assert np.mean(np.array(apart) > 1) > 0.2


def test_every_slider_that_is_long_enough_gets_dots_and_nothing_else_changes():
    rng = np.random.default_rng(3)
    before = practice_chart("extreme slider", rng, 20)
    after = with_dots(before, rng)
    dotted = 0
    for old, new in zip(before.objects, after.objects, strict=True):
        assert replace(new, dots_ms=old.dots_ms) == old or old.kind == SLIDER
        assert (new.start_ms, new.end_ms) == (old.start_ms, old.end_ms)
        assert all(old.start_ms < dot < old.end_ms for dot in new.dots_ms)
        span = (old.end_ms - old.start_ms) / old.slides
        if old.kind == SLIDER and span > 320:
            assert new.dots_ms
            dotted += 1
    assert dotted


def test_a_landing_has_nothing_else_beside_the_slider_and_its_note():
    """Else hundreds of thousands of notes are not enough to learn it."""
    chart = practice_chart("landing", np.random.default_rng(6), 60)
    pairs = list(zip(chart.objects[::2], chart.objects[1::2], strict=False))
    assert len(pairs) > 20
    for slider, note in pairs:
        ends = slider.position_at(slider.end_ms)
        assert np.hypot(note.x - ends[0], note.y - ends[1]) < 1
        assert 44 < note.start_ms - slider.end_ms < 256


def test_covered_clips_show_notes_that_have_just_come_up():
    """These moments are so rare that they have to be asked for."""
    fresh = 0
    for clip in covered_clips(150, np.random.default_rng(2)):
        heads = clip.labels.target[:, clip.labels.target[HEAD] == 1]
        fresh += bool((heads[APPROACH] > NEW[0]).any())
    assert fresh > 100


def test_stacked_clips_show_several_faded_notes_on_one_spot():
    """By chance hardly one picture in two hundred does, with DT."""
    several = 0
    for clip in stacked_clips(60, np.random.default_rng(2)):
        rows, columns = np.nonzero(clip.labels.target[HEAD] == 1)
        faded = clip.labels.target[HIDDEN, rows, columns] > 0
        spots = np.stack([rows, columns], 1)[faded]
        gaps = np.abs(spots[:, None] - spots).max(2)
        several += bool(((gaps > 0) & (gaps < 6)).any())
    assert several > 30


def test_buried_clips_show_notes_below_sliders_mostly_with_rings():
    ringed = below = 0
    for clip in buried_clips(60, np.random.default_rng(2)):
        rows, columns = np.nonzero(clip.labels.target[HEAD] == 1)
        faded = clip.labels.target[HIDDEN, rows, columns] > 0
        ringed += bool((~faded).any())
        below += bool((clip.labels.target[BODY, rows, columns] > 0).any())
    assert ringed > 30 and below > 40
