import numpy as np
import pytest

from osu_vision.control.controller import Controller, Timing
from osu_vision.control.echo import FLASH_MS, Echo, Lead
from osu_vision.perception.perception import Sight
from osu_vision.perception.tracker import Track

FRAME_MS = 16
# From one real play, 100 presses each: how long after a press the last picture
# still showed the note, and when the first one came without it. By the clock
# of the song, the keys had to be about equally early in both stretches.
SMOOTH = """\
38 57, 21 49, 31 52, 38 53, 27 45, 22 40, 12 36, 37 55, 40 59, 31 39, 8 48,
29 41, 12 29, 30 49, 21 39, 34 47, 17 28, 32 51, 12 30, 10 29, 10 34, 25 43,
24 52, 37 47, 7 26, 15 44, 22 58, 14 26, 19 24, 30 53, 10 28, 23 31, 22 58,
19 31, 20 32, 20 28, 23 34, 21 52, 31 55, 23 53, 7 43, 29 40, 23 33, 26 35,
25 42, 19 43, 5 36, 24 44, 58 65, 45 55, 22 40, 27 43, 16 28, 24 36, 23 44,
0 14, 184 203, 36 56, 6 35, 10 37, 24 44, 12 43, 9 35, 22 35, 17 39, 28 40,
16 41, 28 31, 13 31, 23 42, 17 35, 44 65, 38 53, 17 29, 0 21, 33 46, 28 42,
16 40, 12 31, 23 42, 0 14, 19 37, 24 30, 15 32, 23 42, 18 44, 18 33, 20 33,
15 39, 24 33, 23 32, 15 32, 32 50, 0 22, 25 36, 24 42, 36 57, 29 54, 38 48,
21 39"""
BUSY = """\
6 35, 43 75, 36 69, 39 48, 29 53, 28 52, 29 62, 33 63, 37 67, 16 43, 37 61,
8 45, 35 59, 22 52, 37 44, 18 54, 2 41, 42 47, 44 57, 42 47, 14 40, 19 23,
19 52, 52 66, 30 61, 22 56, 43 65, 0 25, 36 71, 36 64, 16 52, 24 64, 29 65,
24 51, 45 76, 51 57, 26 37, 0 36, 29 65, 122 180, 47 72, 0 41, 64 104, 20
55, 32 62, 37 44, 58 93, 37 63, 24 61, 56 73, 14 45, 47 52, 82 116, 10 39,
40 60, 13 49, 37 45, 6 50, 32 65, 48 86, 52 82, 25 31, 2 48, 53 67, 12 46,
31 37, 46 53, 31 68, 10 43, 53 76, 31 62, 27 62, 42 74, 28 57, 28 65, 35 83,
22 52, 50 54, 37 69, 47 52, 27 48, 26 46, 29 65, 32 53, 4 40, 13 41, 60 68,
34 65, 58 88, 67 72, 41 73, 3 37, 30 45, 53 87, 36 62, 28 57, 50 63, 32 64,
47 79, 43 48"""


def watch(echo, delay_ms, presses, misread=0.0, seed=0):
    """Notes that leave the picture this long after their key press."""
    rng = np.random.default_rng(seed)
    for number in range(presses):
        note, at_ms = Track(0, 0), 1000.0 * number
        echo.pressed(note, at_ms)
        gone_ms = delay_ms + FLASH_MS
        gone_ms += (rng.random() < misread) * rng.uniform(20, 200)
        first = at_ms + rng.uniform(0, FRAME_MS)
        for now in np.arange(first, at_ms + 400, FRAME_MS):
            if now - at_ms < gone_ms:
                note.last_seen_ms = now
            echo.look(now)


@pytest.mark.parametrize("delay_ms", [8, 17, 31])
def test_the_delay_is_told_from_when_notes_vanish(delay_ms):
    echo = Echo()
    watch(echo, delay_ms, presses=60, misread=0.2)
    assert echo.delay_ms == pytest.approx(delay_ms, abs=3)


def found_ms(stretch, frame_ms):
    """What the echo tells after a stretch with a picture every `frame_ms`."""
    echo = Echo()
    for number, pair in enumerate(stretch.split(",")):
        shown, gone = (int(value) for value in pair.split())
        note, at_ms = Track(0, 0), 1000.0 * number
        echo.pressed(note, at_ms)
        after = np.arange(gone, gone + 100, frame_ms)
        before = np.arange(shown, -200, -frame_ms)[::-1]
        for since in [*before, *after]:
            if since <= shown:
                note.last_seen_ms = at_ms + since
            echo.look(at_ms + since)
    return echo.delay_ms


def test_slow_pictures_do_not_make_the_keys_seem_slower():
    smooth, busy = found_ms(SMOOTH, 16.0), found_ms(BUSY, 22.9)
    assert busy == pytest.approx(smooth, abs=5)


def test_a_few_presses_tell_nothing():
    echo = Echo()
    watch(echo, 17, presses=10)
    assert echo.delay_ms is None


@pytest.mark.parametrize(
    ("begins_ms", "delay_ms", "finds_ms"),
    [(20, 26, 20), (20, 14, 20), (20, 40, 40), (33, 18, 18)],
)
def test_the_lead_follows_only_an_echo_that_is_far_away(
    begins_ms, delay_ms, finds_ms
):
    lead = Lead(begins_ms, finds=True)
    watch(lead, delay_ms, presses=60)
    assert lead.ms == pytest.approx(finds_ms, abs=3)


@pytest.mark.parametrize(
    ("begins_ms", "shift_ms"), [(0, 0), (40, 0), (30, -5)]
)
def test_the_controller_comes_to_press_on_time(begins_ms, shift_ms):
    """Whatever it begins with, and as far off as the operator wants."""
    delay_ms = 17
    controller = Controller(
        Timing(lead_ms=begins_ms, finds_lead=True, shift_ms=shift_ms)
    )
    notes = [
        Track(60 + 120 * (i % 2), 80, slider_votes=-1, hit_ms=500 + 300 * i)
        for i in range(60)
    ]
    for now in range(notes[-1].hit_ms):
        if now % FRAME_MS == 0:
            for note in notes:
                pressed = [
                    press.at_ms
                    for press in controller.presses
                    if abs(press.at_ms - note.hit_ms) < 100
                ]
                if not pressed or now < pressed[0] + delay_ms + FLASH_MS:
                    note.last_seen_ms = now
            coming = [n for n in notes if abs(n.hit_ms - now) < 600]
            controller.observe(now, Sight(coming, [], False))
        controller.command(now)
    late_ms = controller.presses[-1].at_ms - notes[-1].hit_ms
    assert late_ms == pytest.approx(-delay_ms - shift_ms, abs=3)
