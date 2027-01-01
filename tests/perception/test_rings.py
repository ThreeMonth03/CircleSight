from dataclasses import replace

import cv2
import numpy as np
import pytest
import torch

from osu_vision.frame import HEIGHT, WIDTH, ring_radius
from osu_vision.perception.reading import BIAS_KNOTS, Detection
from osu_vision.perception.ring_network import (
    LINES,
    OLDER_TASK,
    RingNetwork,
    load_rings,
)
from osu_vision.perception.rings import (
    ANGLES,
    FADED,
    OTHER_RING,
    RADII,
    RING,
    SAME_RING,
    UNREAD_DOUBT,
    RingEye,
    bin_at,
    faded_radius,
    lights,
    listed,
    listed_in_both,
    radius_at,
    unroll,
)

RADIUS = 16.0


def ring_image(*rings, radius=RADIUS):
    """Rings in the first colour and note edges in the second."""
    image = np.zeros((HEIGHT, WIDTH, 9), np.uint8)
    for x, y, approach in rings:
        sizes = radius * ring_radius(approach), radius
        for channel, size in enumerate(sizes):
            layer = image[..., channel].copy()
            centre = (16 * x, 16 * y)  # In sixteenths, for true sizes.
            cv2.circle(layer, centre, round(16 * size), 255, 2, shift=4)
            image[..., channel] = layer
    return image


class Reader:
    faded_bias = np.zeros(len(BIAS_KNOTS))


class Brightest(Reader):
    """A reader that calls every bright straight line what its colour says."""

    def __call__(self, pictures):
        line = pictures[..., :3].astype(np.float32).mean(1) / 255
        odds = np.where(line > 0.3, 6 * line, -6.0).transpose(0, 2, 1)
        return np.concatenate([odds, np.full_like(odds[:, :2], -6.0)], 1)


brightest = Brightest()


def head(x, y, approach, **facts):
    return Detection(x, y, 0.9, approach, radius=RADIUS, **facts)


def looked(eye, *given, **more):
    """What is surely there."""
    return eye.look(*given, **more)[0]


def reread(heads, image, read=brightest):
    return looked(RingEye(read), heads, image)


def test_a_ring_becomes_a_straight_line_only_around_its_own_centre():
    image = ring_image((140, 110, 0.5))
    own, beside = unroll(image, [(140, 110), (150, 110)], RADIUS)[..., 0]
    assert own.shape == (ANGLES, RADII)
    column = round(bin_at(ring_radius(0.5)))
    assert (own[:, column - 2 : column + 3].max(1) > 60).all()
    assert (beside[:, column - 2 : column + 3].max(1) > 60).mean() < 0.4


def test_places_near_the_edge_read_darkness_outside_the_picture():
    image = np.full((HEIGHT, WIDTH, 9), 200, np.uint8)
    picture = unroll(image, [(0, 0)], RADIUS)[0]
    outside = picture[ANGLES // 2 : ANGLES // 2 + 8, 5:]
    assert outside.max() == 0


def test_radii_and_bins_are_each_others_inverse():
    for radius in (0.8, 1.0, 3.97):
        assert radius_at(bin_at(radius)) == pytest.approx(radius)


def test_a_ring_between_two_bins_is_read_between_them():
    odds = np.full(RADII, -9.0)
    odds[30:32] = 1.0, 0.99
    ((radius, _),) = listed(odds)
    assert radius_at(30) < radius < radius_at(31)


def test_a_line_right_beside_another_does_not_pull_it_over():
    places = np.array([30.1, 33.3])
    gaps = np.arange(RADII) - places[:, None]
    chance = np.exp(-(gaps**2) / (2 * 0.9**2)).max(0).clip(1e-4, 1 - 1e-4)
    found = [radius for radius, _ in listed(np.log(chance / (1 - chance)))]
    assert found == pytest.approx(list(radius_at(places)), abs=0.002)


def test_notes_that_the_detector_blended_are_told_apart():
    """Two notes on one spot, read once and with an average in between."""
    image = ring_image((140, 110, 0.2), (140, 110, 0.5))
    found = reread([head(140, 110, 0.35)], image)
    readings = sorted(note.approach for note in found)
    assert readings == pytest.approx([0.2, 0.5], abs=0.03)


def test_a_wrong_idea_of_the_size_does_not_shift_the_approach():
    """The detector is a few percent off; the edge of the note is not."""
    image = ring_image((140, 110, 0.4), (60, 100, 0.2))
    heads = [
        Detection(x, y, 0.9, 0.3, radius=0.94 * RADIUS)
        for x, y in ((140, 110), (60, 100))
    ]
    eye = RingEye(brightest)
    for _ in range(30):  # First from this frame alone, then from memory.
        found = looked(eye, heads, image)
        readings = sorted(note.approach for note in found)
        assert readings == pytest.approx([0.2, 0.4], abs=0.02)
        sizes = [note.radius for note in found]
        assert sizes == pytest.approx([RADIUS] * 2, rel=0.03)


def test_a_wrong_size_from_the_start_is_given_up():
    """Something small in a menu must not spoil the map that follows."""
    eye = RingEye(brightest)
    small = 0.7 * RADIUS
    menu = ring_image((60, 60, 0.3), radius=small)
    for _ in range(100):
        looked(eye, [Detection(60, 60, 0.9, 0.3, radius=small)], menu)
    image = ring_image((140, 110, 0.4))
    ((note),) = looked(eye, [head(140, 110, 0.3)], image)
    assert note.approach == pytest.approx(0.4, abs=0.03)
    assert note.radius == pytest.approx(RADIUS, rel=0.03)


@pytest.mark.parametrize("alone", [False, True])
def test_a_cursor_that_passes_for_a_small_note_spoils_nothing(alone):
    """In a real Glacierfall it halved the size, and with it the readings."""
    eye, image = RingEye(brightest), ring_image((140, 110, 0.4))
    note, cursor = head(140, 110, 0.3), Detection(60, 60, 0.9, 0.5, radius=5)
    for _ in range(30):
        looked(eye, [note], image)
    if alone:
        looked(eye, [cursor], image)
    ((told),) = looked(eye, [cursor, note], image)
    assert (told.x, told.y) == (140, 110)
    assert told.approach == pytest.approx(0.4, abs=0.02)
    assert told.radius == pytest.approx(RADIUS, rel=0.03)


def test_the_size_is_forgotten_when_another_map_begins():
    eye, large = RingEye(brightest), 1.5 * RADIUS
    for _ in range(30):
        looked(eye, [head(140, 110, 0.3)], ring_image((140, 110, 0.4)))
    image = ring_image((60, 60, 0.2), (140, 110, 0.4), radius=large)
    notes = [
        Detection(x, y, 0.9, 0.5, radius=large)
        for x, y in ((60, 60), (140, 110))
    ]
    for now in range(0, 300, 16):
        told = looked(eye, notes, image, now_ms=float(now))
        readings = sorted(note.approach for note in told)
        assert readings == pytest.approx([0.2, 0.4], abs=0.03)


def test_one_ring_asked_for_twice_stays_one_note():
    image = ring_image((140, 110, 0.4))
    twice = [head(140, 110, 0.41), head(141, 110, 0.6)]
    ((note),) = reread(twice, image)
    assert note.approach == pytest.approx(0.4, abs=0.03)


class TightPair(Reader):
    """A reader that lists two notes which are due right after each other.

    From the first two places it sees both, from any other only one.
    """

    def __call__(self, pictures):
        odds = np.full((len(pictures), LINES, RADII), -6.0)
        odds[:, RING, round(bin_at(ring_radius(0.40)))] = 4.0
        odds[1:, RING, round(bin_at(ring_radius(0.40)))] = 5.0
        odds[:, OTHER_RING, round(bin_at(ring_radius(0.42)))] = 3.0
        odds[2:, OTHER_RING] = -6.0
        return odds


@pytest.mark.parametrize("heads", [1, 2, 3])
def test_two_notes_that_are_due_almost_together_stay_two(heads):
    """However many heads the detector sees on the spot."""
    asked = [head(140 + i, 110, 0.41) for i in range(heads)]
    found = reread(asked, ring_image(), TightPair())
    readings = sorted(note.approach for note in found)
    assert readings == pytest.approx([0.40, 0.42], abs=0.01)


@pytest.mark.parametrize(
    ("chances", "notes"),
    [((0.3, 0.3), 1), ((0.55, 0.45), 1), ((0.9, 0.8), 2), ((0.3, 0), 0)],
)
def test_a_line_in_both_answers_is_as_sure_as_both_together(chances, notes):
    """It is one note then, but two when each answer is sure by itself."""
    odds = np.full((2, RADII), -9.0)
    for line, place, chance in zip(odds, (40, 41), chances, strict=True):
        line[place] = np.log((chance + 1e-4) / (1 - chance))
    found = listed_in_both(odds, SAME_RING + 1e-6)
    assert len(found) == notes
    assert all(radius_at(40) <= radius <= radius_at(41) for radius, _ in found)


def test_an_older_network_tells_what_it_told_before(tmp_path):
    network, path = RingNetwork().eval(), tmp_path / "rings.pt"
    older = network.state_dict()
    for name in ("lines.weight", "lines.bias"):
        older[name] = older[name][:OTHER_RING]
    for name in ("whole.6.weight", "whole.6.bias"):
        older[name] = older[name][:RADII]
    torch.save({"model": older, "task": OLDER_TASK}, path)
    pictures = torch.rand(2, 9, ANGLES, RADII)
    with torch.inference_mode():
        then, now = network(pictures), load_rings(path, "cpu")(pictures)
    torch.testing.assert_close(now[:, :OTHER_RING], then[:, :OTHER_RING])
    assert (now[:, OTHER_RING:] < -10).all()


def test_each_ring_goes_to_the_kind_of_note_that_was_read_closest():
    image = ring_image((140, 110, 0.2), (140, 110, 0.6))
    heads = [
        head(140, 110, 0.25, is_slider=True),
        head(140, 110, 0.55, is_slider=False),
    ]
    found = sorted(reread(heads, image), key=lambda note: note.approach)
    assert [note.is_slider for note in found] == [True, False]


def test_notes_for_which_nothing_is_listed_keep_their_first_reading():
    image = ring_image()
    heads = [head(140, 110, 0.4, hidden=True), head(60, 60, 0.3)]
    assert reread(heads, image) == heads


class FadedStack(Reader):
    """A reader that always lists three faded notes and one ring."""

    def __call__(self, pictures):
        odds = np.full((len(pictures), LINES, RADII), -6.0)
        for approach in (0.5, 0.75, 0.95):  # The last one is too faint.
            odds[:, FADED, round(bin_at(faded_radius(approach)))] = 5.0
        odds[:, RING, round(bin_at(ring_radius(0.2)))] = 5.0
        return odds


def test_with_hidden_the_faded_notes_of_a_stack_are_told_apart():
    """Rings do not count for notes that have none, and faded ones do."""
    blend = head(140, 110, 0.62, hidden=True)
    found = reread([blend], ring_image(), FadedStack())
    readings = sorted(note.approach for note in found)
    assert readings == pytest.approx([0.5, 0.75], abs=0.01)
    assert all(note.hidden for note in found)


@pytest.mark.parametrize(("apart", "notes"), [(0.4, 2), (0.8, 4)])
def test_with_hidden_heads_of_one_stack_tell_of_the_same_notes(apart, notes):
    heads = [
        head(140 + apart * RADIUS * n, 110, 0.5 + 0.25 * n, hidden=True)
        for n in range(2)
    ]
    assert len(reread(heads, ring_image(), FadedStack())) == notes


def seen_notes(eye, image, spots, hidden):
    for x in spots:
        looked(eye, [head(x, 60, 0.6, hidden=hidden)], image)


@pytest.mark.parametrize("hidden", [False, True])
def test_with_hidden_a_ring_beside_a_ball_is_the_circle_around_it(hidden):
    """In a real Glacierfall with HDHRDT these passed for notes due at once."""
    eye, image = RingEye(brightest), ring_image((140, 110, 0.2))
    seen_notes(eye, image, (30, 90, 150, 210), hidden)
    ball = Detection(144, 110, 0.9, 0.0)
    told = looked(eye, [head(140, 110, 0.2)], image, [ball], now_ms=100.0)
    assert len(told) == (0 if hidden else 1)
    # It closes and fades for a while after the ball has gone.
    assert len(looked(eye, [head(140, 110, 0.2)], image, (), 300.0)) == len(
        told
    )
    assert len(looked(eye, [head(140, 110, 0.2)], image, (), 400.0)) == 1


def test_with_hidden_the_first_note_keeps_its_ring():
    """Shapes in the picture behind a real FREEDOM DiVE told of HD already."""
    eye, image = RingEye(brightest), ring_image((140, 110, 0.7))
    seen_notes(eye, image, (30, 90, 150, 210), hidden=True)
    [first] = looked(eye, [head(140, 110, 0.7)], image)
    assert first.approach == pytest.approx(0.7, abs=0.02)


def test_a_few_bends_of_sliders_do_not_tell_of_hidden():
    """In a real KATASTROPHE they did, and a whole stack was thrown away."""
    eye, image = RingEye(brightest), ring_image((140, 110, 0.2))
    for x in (30, 90, 150, 210, 250):
        bend = replace(head(x, 60, 0.6, hidden=True), score=0.5)
        looked(eye, [bend], image)
    ball = Detection(144, 110, 0.9, 0.0)
    assert looked(eye, [head(140, 110, 0.2)], image, [ball])


def test_hidden_is_not_turned_on_in_the_middle_of_a_song():
    eye, image = RingEye(brightest), ring_image((140, 110, 0.2))
    seen_notes(eye, image, range(20, 260, 20), hidden=False)
    seen_notes(eye, image, (30, 90, 150, 210, 250), hidden=True)
    ball = Detection(144, 110, 0.9, 0.0)
    assert looked(eye, [head(140, 110, 0.2)], image, [ball])


def test_one_shape_that_stays_does_not_tell_of_hidden():
    eye, image = RingEye(brightest), ring_image((140, 110, 0.2))
    seen_notes(eye, image, [90] * 30, hidden=True)
    ball = Detection(144, 110, 0.9, 0.0)
    assert looked(eye, [head(140, 110, 0.2)], image, [ball])


def test_what_may_be_a_note_is_told_apart_with_the_time_of_its_ring():
    """In KATASTROPHE sliders on top of each other made notes this faint."""
    image = ring_image((140, 110, 0.4), (60, 60, 0.2))
    faint = [
        replace(head(60, 60, 0.3, is_slider=True), score=0.15),
        replace(head(220, 60, 0.5), score=0.35),  # There is nothing.
        replace(head(141, 110, 0.4), score=0.2),  # It is told already.
    ]
    surely, perhaps = RingEye(brightest).look(
        [head(140, 110, 0.4)], image, unsure=faint
    )
    assert [note.x for note in surely] == [140]
    ringed, bare = perhaps
    assert (ringed.x, ringed.score, ringed.is_slider) == (60, 0.15, True)
    assert ringed.approach == pytest.approx(0.2, abs=0.02)
    assert (bare.x, bare.approach) == (220, 0.5)
    assert ringed.doubt < 0.04 < UNREAD_DOUBT <= bare.doubt


def test_what_may_be_a_note_is_told_when_nothing_is_sure():
    faint = replace(head(60, 60, 0.3), score=0.15)
    eye, image = RingEye(brightest), ring_image((60, 60, 0.2))
    surely, [perhaps] = eye.look([], image, unsure=[faint])
    assert not surely
    assert perhaps.approach == pytest.approx(0.2, abs=0.02)


def test_with_hidden_what_looks_like_the_circle_of_a_ball_is_not_lost():
    """Somebody who knows more may find that it is a note all the same."""
    eye, image = RingEye(brightest), ring_image((140, 110, 0.2))
    seen_notes(eye, image, (30, 90, 150, 210), hidden=True)
    ball = Detection(144, 110, 0.9, 0.0)
    surely, [perhaps] = eye.look([head(140, 110, 0.2)], image, [ball], 100.0)
    assert not surely
    assert (perhaps.x, perhaps.hidden) == (140, False)


def test_a_note_is_told_how_bright_it_is_and_what_is_around_it():
    image = np.zeros((HEIGHT, WIDTH, 9), np.uint8)
    image[..., :3] = 51
    newest = image[..., :3].copy()
    cv2.circle(newest, (60, 60), 16, (204, 204, 204), -1)
    image[..., :3] = newest
    inside, _, around = lights(unroll(image, [(60, 60)], RADIUS))[0]
    assert inside == pytest.approx(0.8, abs=0.02)
    assert around == pytest.approx(0.2, abs=0.02)
    told = reread([head(60, 60, 0.5)], image)[0]
    assert told.light[0] == pytest.approx(0.8, abs=0.02)
