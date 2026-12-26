import numpy as np
import pytest

from osu_vision.control.echo import FLASH_MS, Lead
from osu_vision.learned.answer import BIN_MS, BINS, KNOTS, NOTED, Answer
from osu_vision.learned.journal import FIRST_PRESS
from osu_vision.learned.pilot import TAUGHT_DELAY_MS, LearnedPilot
from osu_vision.perception.perception import Reading
from osu_vision.perception.reading import Detection

FRAME_MS, WAIT_MS = 22, 25
SPOT = 143.5, 111.5  # Where the cursor begins.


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
    for now in np.arange(0.0, every_ms * notes, FRAME_MS):
        moment = now - delay_ms
        # Shown from 250 ms before.
        due = every_ms * ((moment + 250) // every_ms)
        shown = moment - FLASH_MS
        hit = any(abs(at - due) < 150 and at <= shown for at in presses)
        left = (due - moment) / 1000
        heads = [] if hit else [Detection(*SPOT, 1.0, left)]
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
    lead = Lead(20, finds=True)
    pilot, presses = play(lead, 30, 90, every_ms)
    assert pilot.lead_ms == pytest.approx(30, abs=4)
    late = errors(presses, every_ms)[-20:]
    assert np.median(late) == pytest.approx(0, abs=4)
