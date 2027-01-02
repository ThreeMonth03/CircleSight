import numpy as np
import pytest

from osu_vision.control.echo import FLASH_MS, Lead
from osu_vision.learned.answer import (
    BESIDE_PX,
    BIN_MS,
    BINS,
    KNOTS,
    NOTED,
    Answer,
)
from osu_vision.learned.journal import CENTRE, FIRST_PRESS
from osu_vision.learned.pilot import TAUGHT_DELAY_MS, LearnedPilot
from osu_vision.perception.perception import Reading
from osu_vision.perception.reading import Detection

FRAME_MS, WAIT_MS = 16, 25
# Where the cursor waits when there is nothing to see, as this player never
# moves it.
SPOT = CENTRE.real + BESIDE_PX, CENTRE.imag


class Reader:
    """Presses when the ring of the soonest note closes, like a good player.

    A ring takes a second to close here, and the player was taught with a
    delay, so it presses that much before the note is due.
    """

    def begin(self):
        return self

    def __call__(self, _captured_ms, table, own):
        press = np.zeros((NOTED, BINS))
        press[:, -1] = 20
        # A note that it just hit stays in the pictures for a while.
        if table[0, 0] and own[FIRST_PRESS] > 200:
            left_ms = 1000 * table[0, 3] - TAUGHT_DELAY_MS
            if left_ms < 180:
                press[0, -1] = 0
                press[0, max(0, round(left_ms / BIN_MS))] = 20
        return Answer(np.zeros((KNOTS, 2)), press, np.full(KNOTS, -9.0))


def play(lead, delay_ms, notes, every_ms=400):
    """Notes at one spot, in pictures of `delay_ms` ago.

    Returns the pilot and when it pressed.
    """
    pilot, presses = LearnedPilot(Reader(), lead), []
    # It begins with nothing to see, so that the cursor goes to its spot.
    for now in np.arange(-1120.0, every_ms * notes, FRAME_MS):
        moment = now - delay_ms
        # Shown from 250 ms before.
        due = every_ms * ((moment + 250) // every_ms)
        shown = moment - FLASH_MS
        hit = any(abs(at - due) < 150 and at <= shown for at in presses)
        left = (due - moment) / 1000
        seen = now >= 0 and not hit
        heads = [Detection(*SPOT, 1.0, left)] if seen else []
        reading = Reading(heads, [], False)
        plan = pilot.plan(now, lambda seen=reading: seen, WAIT_MS)
        count = plan.commands[0].press
        for tick, command in enumerate(plan.commands[:FRAME_MS]):
            if command.press != count:
                count = command.press
                presses.append(plan.from_ms + tick)
    return pilot, np.array(presses)


def errors(presses, every_ms=400):
    return (presses + every_ms / 2) % every_ms - every_ms / 2


@pytest.mark.parametrize("delay_ms", [17, 30])
def test_a_delay_that_is_known_is_made_up_for(delay_ms):
    """Also one that is longer than what the player was taught."""
    _, presses = play(Lead(delay_ms), delay_ms, notes=12)
    assert len(presses) >= 10
    assert np.median(errors(presses)) == pytest.approx(0, abs=3)


@pytest.mark.parametrize("every_ms", [400, 300])
def test_it_finds_the_delay_from_when_notes_vanish(every_ms):
    """Also when the next note shows up at the same spot right after."""
    lead = Lead(5, finds=True)
    pilot, presses = play(lead, 30, 90, every_ms)
    assert pilot.lead_ms == pytest.approx(30, abs=4)
    late = errors(presses, every_ms)[-20:]
    assert np.median(late) == pytest.approx(0, abs=4)


def test_it_does_not_wait_where_it_would_hide_a_spinner():
    pilot = LearnedPilot(Reader(), Lead(17))
    nothing = Reading([], [], False)
    for now in np.arange(0.0, 1500, FRAME_MS):
        plan = pilot.plan(now, lambda: nothing, WAIT_MS)
    last = plan.commands[-1]
    assert abs(complex(last.x, last.y) - CENTRE) > 15


def test_a_note_in_the_middle_is_not_avoided():
    pilot = LearnedPilot(Reader(), Lead(17))
    spot = CENTRE.real, CENTRE.imag
    note = Reading([Detection(*spot, 1.0, 0.5)], [], False)
    for now in np.arange(0.0, 500, FRAME_MS):
        plan = pilot.plan(now, lambda: note, WAIT_MS)
    last = plan.commands[-1]
    assert abs(complex(last.x, last.y) - CENTRE) < 1


def test_it_keeps_still_on_the_loading_screen():
    """The logo there looks like a note, and the game waits for calm."""
    pilot = LearnedPilot(Reader(), Lead(17))
    for now in np.arange(0.0, 3000, FRAME_MS):
        ring = 0.5 - now % 500 / 1000
        logo = Detection(144, 62, 1.0, ring, radius=11.3)
        reading = Reading([logo], [], False)
        plan = pilot.plan(now, lambda seen=reading: seen, WAIT_MS)
        assert {(c.x, c.y, c.press) for c in plan.commands} == {
            (CENTRE.real, CENTRE.imag, 0)
        }


def test_a_note_in_the_middle_is_not_left_when_it_fades():
    """With Hidden nothing shows it any more, and it is still to be hit."""
    pilot = LearnedPilot(Reader(), Lead(17))
    spot, hits = (CENTRE.real, CENTRE.imag), {}
    for now in np.arange(0.0, 1400, FRAME_MS):
        # The first one teaches how long notes stay.
        left = [(due_ms - now) / 1000 for due_ms in (800, 1400)]
        heads = [
            Detection(*spot, 1.0, share, hidden=True)
            for share in left
            if 0.3 < share < 1
        ]
        reading = Reading(heads, [], False)
        plan = pilot.plan(now, lambda seen=reading: seen, WAIT_MS)
        for command in plan.commands[:FRAME_MS]:
            hits.setdefault(command.press, complex(command.x, command.y))
    assert abs(hits[2] - CENTRE) < 1
