import numpy as np
import pytest

from osu_vision.perception.fading import Fading, stay_told_by
from osu_vision.perception.pace import Pace
from osu_vision.perception.reading import Detection


def brightness(age: np.ndarray, stay_ms: float) -> np.ndarray:
    """As the game draws a note with HD, without its dimming."""
    left = 1 - age / stay_ms
    return np.clip(np.minimum((1 - left) / 0.4, (left - 0.3) / 0.3), 0, 1)


def looks(stay_ms, every_ms=14.0, around=0.0, bright=0.3):
    """From when the detector notices a note until it loses it."""
    times = np.arange(0.17 * stay_ms, 0.6 * stay_ms, every_ms)
    light = around + bright * brightness(times, stay_ms)
    return times, np.stack([light, light, np.full_like(light, around)], 1)


def watch(tells, stay_ms, notes, leans=1.0, **head):
    """Lone notes, whose approach seems to pass faster than it does."""
    told = []
    for number in range(notes):
        times, lights = looks(stay_ms)
        for age, light in zip(times, lights, strict=True):
            x = 30.0 + 60 * (number % 4)
            approach = 1 - age / stay_ms / leans
            note = Detection(x, 80, 1.0, approach, hidden=True, **head)
            note = Detection(**{**note.__dict__, "light": tuple(light)})
            told.append(tells(number * (stay_ms + 100) + age, [note]))
    return told


@pytest.mark.parametrize("stay_ms", [300.0, 800.0, 1800.0])
@pytest.mark.parametrize("around", [0.0, 0.05])
def test_brightness_tells_how_long_a_note_stays(stay_ms, around):
    told = stay_told_by(*looks(stay_ms, around=around))
    # Nothing was dimmed here, so the correction for that is off by 4 %.
    assert told == pytest.approx(stay_ms, rel=0.06)


def test_a_bright_background_tells_nothing():
    assert stay_told_by(*looks(600.0, around=0.25)) is None


def test_a_note_that_only_comes_up_tells_nothing():
    times, lights = looks(600.0)
    early = times < 0.4 * 600
    assert stay_told_by(times[early], lights[early]) is None


def test_sliders_and_crowded_notes_are_left_out():
    """The body of a slider stays bright, and so does a note behind another."""
    fading = Fading()
    assert not any(watch(fading.add, 400.0, 3, is_slider=True))

    def crowded(now_ms, heads):
        beside = Detection(heads[0].x + 30, 80, 1.0, 0.5, hidden=True)
        return fading.add(now_ms, [*heads, beside])

    assert not any(watch(crowded, 400.0, 3))


def test_brightness_outweighs_approaches_that_lean():
    """A real EXILE with HDHRDT: 256 ms were told in place of 300.

    No ring was read, and the whole song was pressed 15 ms early.
    """
    pace = Pace()
    watch(pace.add, 300.0, 12, leans=0.86)
    assert pace.ms == pytest.approx(300.0, rel=0.05)
