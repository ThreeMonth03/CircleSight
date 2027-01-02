import numpy as np

from osu_vision.learned.curtain import ABSENT_MS, GONE_MS, Curtain
from osu_vision.perception.reading import Detection

FRAME_MS = 20
LOGO = Detection(144, 62, 1.0, 0.5, radius=11.3)
NOTE = Detection(50, 50, 1.0, 1.0)


def up_at(shown):
    """The first moment of two seconds at which the curtain is up."""
    curtain = Curtain()
    for now in np.arange(0.0, 2000, FRAME_MS):
        if curtain.look(now, [shown(now)] if shown(now) else []):
            return now
    return None


def test_the_logo_alone_keeps_it_closed():
    assert up_at(lambda now: LOGO) is None


def test_it_stays_closed_when_the_logo_is_missed_for_a_moment():
    """As happened for 180 ms on a light picture."""
    assert up_at(lambda now: LOGO if now % 400 > 180 else None) is None


def test_it_stays_closed_while_the_logo_is_yet_to_come():
    """As when somebody starts it right after choosing the song."""
    assert up_at(lambda now: LOGO if now >= 400 else None) is None


def test_it_opens_soon_after_the_logo_is_gone():
    left_ms = 1000
    opened = up_at(lambda now: LOGO if now < left_ms else None)
    assert opened - left_ms < GONE_MS + FRAME_MS


def test_a_note_anywhere_else_opens_it_at_once():
    """However short the time was without any: the first note counts."""
    assert up_at(lambda now: NOTE if now >= 300 else None) == 300


def test_a_first_note_of_another_size_is_not_the_logo():
    """M.E.C.O. begins right there, and its first ring tells how long notes
    stay. Without it a whole song with EZHDHT was played out of time.
    """
    note = Detection(144, 62, 1.0, 1.0, radius=22.7)
    assert up_at(lambda now: note) == 0


def test_a_first_note_in_the_place_of_the_logo_is_played():
    opened = up_at(lambda now: LOGO if now >= ABSENT_MS else None)
    assert opened == ABSENT_MS
