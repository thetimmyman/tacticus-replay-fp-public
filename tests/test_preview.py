"""The headless preview exists to catch coordinate bugs cheaply."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import pytest

from replay_fp.clock import Pacing
from replay_fp.preview import PreviewStyle, frame_times, render_ascii, render_svg
from replay_fp.schema import Timeline
from replay_fp.tracks import PlaybackModel


@pytest.fixture
def model(timeline: Timeline) -> PlaybackModel:
    return PlaybackModel(timeline, Pacing(turn_gap=1.0, move=1.0, ability=1.0))


def test_svg_is_well_formed_xml(model: PlaybackModel) -> None:
    root = ET.fromstring(render_svg(model, 0.0))
    assert root.tag.endswith("svg")


def test_svg_draws_one_polygon_per_board_cell(model: PlaybackModel) -> None:
    svg = render_svg(model, 0.0, style=PreviewStyle(show_labels=False, show_hp=False))
    scene = model.timeline.scene
    polygons = svg.count("<polygon")
    boss_tiles = sum(len(u.footprint) for u in scene.units if len(u.footprint) > 1)
    assert polygons == scene.board_width * scene.board_height + boss_tiles


def test_svg_marks_the_multi_tile_boss_area(model: PlaybackModel) -> None:
    """A 7-hex boss must read as an area, not a dot."""
    svg = render_svg(model, 0.0)
    assert 'fill-opacity="0.22"' in svg


def test_svg_draws_a_circle_per_visible_unit(model: PlaybackModel) -> None:
    svg = render_svg(model, 0.0)
    assert svg.count("<circle") == len(model.sample(0.0).units)


def test_moving_units_get_a_motion_trail(model: PlaybackModel) -> None:
    """Mid-move must look different from settled — this is the animation proof."""
    move = next(b for b in model.beats if b.kind == "move")
    mid = render_svg(model, move.t_start + move.duration / 2)
    settled = render_svg(model, 0.0)
    assert "stroke-dasharray" in mid
    assert "stroke-dasharray" not in settled


def test_unit_actually_moves_between_frames(model: PlaybackModel) -> None:
    def hero_x(t: float) -> float:
        found = re.search(r'<circle data-unit="hero" cx="(-?[\d.]+)"', render_svg(model, t))
        assert found, "hero circle not found"
        return float(found.group(1))

    move = next(b for b in model.beats if b.kind == "move")
    assert hero_x(move.t_start) != hero_x(move.t_start + move.duration / 2)


def test_every_unit_is_addressable_in_the_svg(model: PlaybackModel) -> None:
    svg = render_svg(model, 0.0)
    rendered = set(re.findall(r'<circle data-unit="([^"]*)"', svg))
    assert rendered == {u.unit_id for u in model.sample(0.0).units}


def test_labels_and_hp_bars_are_optional(model: PlaybackModel) -> None:
    bare = render_svg(model, 0.0, style=PreviewStyle(show_labels=False, show_hp=False))
    assert "<text" in bare  # the caption survives
    assert bare.count("<rect") == 1  # background only, no HP bars


def test_hp_bar_clamps_when_hp_exceeds_max(model: PlaybackModel) -> None:
    """Buffed units sample above max HP; the bar must not overflow its track."""
    for track in model.tracks.values():
        track.hp_points = [(0.0, track.max_hp * 3)] if track.max_hp else []
        track.index()
    svg = render_svg(model, 0.0)
    widths = [float(w) for w in re.findall(r'<rect [^>]*width="([\d.]+)" height="2.5"', svg)]
    assert widths, "no HP bars rendered"
    assert len(set(round(w, 2) for w in widths)) == 1, "a bar exceeded its track"


def test_caption_reports_where_you_are(model: PlaybackModel) -> None:
    svg = render_svg(model, model.duration)
    assert "GB_Test_01" in svg
    assert "turn" in svg and "beat" in svg


def test_svg_escapes_untrusted_ids(model: PlaybackModel) -> None:
    model.tracks["hero"].unit_id = "<script>x</script>"
    assert "<script>" not in render_svg(model, 0.0)


def test_ascii_grid_matches_the_board(model: PlaybackModel) -> None:
    rows = render_ascii(model, 0.0).splitlines()
    grid = [r for r in rows if set(r.strip()) <= set(". @x# ")and r.strip()]
    assert len(grid) == model.timeline.scene.board_height


def test_ascii_shows_boss_footprint_and_teams(model: PlaybackModel) -> None:
    art = render_ascii(model, 0.0)
    assert art.count("#") >= 4  # the 4-hex boss
    assert "@" in art


def test_frame_times_span_the_playback(model: PlaybackModel) -> None:
    times = frame_times(model, 5)
    assert times[0] == 0.0
    assert times[-1] == pytest.approx(model.duration)
    assert times == sorted(times)


def test_frame_times_edge_cases(model: PlaybackModel) -> None:
    assert frame_times(model, 1) == [0.0]
    with pytest.raises(ValueError):
        frame_times(model, 0)


def test_preview_survives_an_empty_timeline() -> None:
    empty = PlaybackModel(Timeline())
    assert ET.fromstring(render_svg(empty, 0.0)).tag.endswith("svg")
    assert render_ascii(empty, 0.0)
