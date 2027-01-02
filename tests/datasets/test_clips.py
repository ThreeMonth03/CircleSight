from dataclasses import replace

import numpy as np

from osu_vision.datasets import clips
from osu_vision.datasets.beatmap import CIRCLE, SPINNER, Chart, HitObject
from osu_vision.datasets.clips import chart_clip
from osu_vision.datasets.labels import COLUMNS, ROWS
from osu_vision.datasets.scene import Timeline
from osu_vision.datasets.style import fit_chart, lab_style
from osu_vision.frame import HEAD, SPIN


def a_spinner(hidden, rests_px, monkeypatch, seed=0):
    """A picture in the middle of one, and what is asked for."""
    monkeypatch.setattr(clips, "RESTS_SHARE", 1.0)
    monkeypatch.setattr(clips, "RESTS_PX", rests_px)
    monkeypatch.setattr(clips, "LIGHT_SHARE", 0.0)
    monkeypatch.setattr(clips, "OTHER_CURSORS", 0.0)
    rng = np.random.default_rng(seed)
    objects = [
        HitObject(CIRCLE, 60, 60, 0, 0),
        HitObject(SPINNER, 256, 192, 1000, 3000, True),
    ]
    chart = Chart("a spinner", 4, 9, 8, objects)
    style = replace(lab_style(rng, chart), hidden=hidden)
    timeline = Timeline(fit_chart(chart, style))
    return chart_clip(timeline, style, rng, now=2000.0).labels


def test_a_dot_that_the_cursor_hides_is_not_asked_for(monkeypatch):
    """Otherwise an empty field would teach to see a spinner."""
    weights = [
        a_spinner(True, 0.0, monkeypatch, seed).weight[SPIN].max()
        for seed in range(20)
    ]
    assert 0 in weights  # Some pictures show no cursor.
    shown = a_spinner(False, 0.0, monkeypatch).weight[SPIN]
    assert shown.max() == 1


def test_a_dot_beside_the_cursor_is_asked_for(monkeypatch):
    labels = [a_spinner(True, 30.0, monkeypatch, seed) for seed in range(20)]
    asked = [label.weight[SPIN].max() for label in labels]
    assert np.mean(asked) > 0.7
    assert all(label.target[SPIN].max() == 1 for label in labels)


def test_notes_across_an_edge_are_practised(monkeypatch):
    """Enough of them shows to hit them, so the network must tell them."""
    monkeypatch.setattr(clips, "EDGE_SHARE", 1.0)
    monkeypatch.setattr(clips, "MENU_SHARE", 0.0)
    drawn = clips.sample_clips([], 60, np.random.default_rng(3))
    rows, columns = [], []
    for clip in drawn:
        row, column = np.nonzero(clip.labels.target[HEAD] == 1)
        rows.extend(row)
        columns.extend(column)
    for cells, last in (rows, ROWS - 1), (columns, COLUMNS - 1):
        assert cells.count(0) >= 3
        assert cells.count(last) >= 3
