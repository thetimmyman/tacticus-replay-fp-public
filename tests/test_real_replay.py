"""Integration test against a real capture.

Replay corpora are gitignored on purpose, and the engine lives in another
checkout. Neither is guaranteed present, so this SKIPS rather than fails when
they are missing — a missing corpus is not a regression.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from replay_fp import bridge
from replay_fp.catalog import measure
from replay_fp.ingest import find_replays
from replay_fp.preview import render_ascii, render_svg
from replay_fp.timeline import build_timeline
from replay_fp.tracks import PlaybackModel

_CORPUS_ENV = "TACTICUS_REPLAY_CORPUS"
_DEFAULT_CORPUS = Path.home() / "replays"


def _find_replay() -> Path | None:
    """The largest capture: a battle abandoned at the start has nothing to play."""
    root = Path(os.environ.get(_CORPUS_ENV, _DEFAULT_CORPUS)).expanduser()
    return max(find_replays(root), key=lambda p: p.stat().st_size, default=None)


pytestmark = pytest.mark.skipif(
    not bridge.is_available() or _find_replay() is None,
    reason=f"needs the engine ({bridge.ENV_VAR}) and a replay corpus ({_CORPUS_ENV})",
)


@pytest.fixture(scope="module")
def timeline():
    return build_timeline(_find_replay())


def test_real_replay_yields_a_board(timeline) -> None:
    assert timeline.scene.board_id
    assert timeline.scene.board_width > 0
    assert timeline.scene.board_height > 0


def test_real_replay_yields_a_roster_with_footprints(timeline) -> None:
    assert timeline.scene.units, "entity_map produced no units"
    assert any(u.footprint for u in timeline.scene.units)


def test_real_replay_has_a_playable_timeline(timeline) -> None:
    assert timeline.turns >= 1
    assert timeline.of_kind("move"), "no movement to animate"
    assert timeline.of_kind("damage"), "no damage to visualise"


def test_every_move_has_a_destination_and_an_actor(timeline) -> None:
    for move in timeline.of_kind("move"):
        assert move.data.get("to") is not None
        assert move.actor


def test_movement_chains_are_continuous(timeline) -> None:
    """No unit may teleport: each move must depart where the last one ended.

    A break here means the cursor that threads positions through beats has
    desynced, which renders as a unit blinking across the board.
    """
    model = PlaybackModel(timeline)
    for track in model.tracks.values():
        for earlier, later in zip(track.moves, track.moves[1:]):
            if later.is_relocation:
                continue  # a respawn legitimately places the unit elsewhere
            assert later.frm == earlier.to, (
                f"{track.unit_id} teleported: ended at {earlier.to}, "
                f"next move departs from {later.frm}"
            )
        walks = [s for s in track.moves if not s.is_relocation]
        if walks and not any(s.is_relocation for s in track.moves):
            assert walks[0].frm == track.origin


def test_respawned_units_render_where_they_respawned(timeline) -> None:
    """A respawn must place the unit, not leave it at its original hex."""
    model = PlaybackModel(timeline)
    checked = 0
    for track in model.tracks.values():
        for segment in track.moves:
            if not segment.is_relocation:
                continue
            checked += 1
            frm, to, _ = track.position_at(segment.t_start)
            assert frm == segment.to and to == segment.to, (
                f"{track.unit_id} respawned at {segment.to} but renders at {frm}"
            )
    assert checked, "corpus contained no respawns to verify"


def test_respawns_are_instant_not_interpolated(timeline) -> None:
    """A unit popping back in must not glide there from where it died."""
    model = PlaybackModel(timeline)
    for track in model.tracks.values():
        for segment in track.moves:
            if segment.is_relocation:
                assert segment.t_end == segment.t_start
                assert segment.frm == segment.to


def test_playback_is_sampleable_end_to_end(timeline) -> None:
    model = PlaybackModel(timeline)
    assert model.duration > 0
    for t in (0.0, model.duration / 2, model.duration):
        snapshot = model.sample(t)
        assert snapshot.units
        assert all(u.hp >= 0 for u in snapshot.units)


def test_catalog_scores_a_real_replay(timeline) -> None:
    """Damage must attribute to the player team and the composition must be 5+1."""
    metric = measure(timeline)
    assert metric.damage_dealt > 0
    assert metric.damage_dealt > metric.damage_taken
    assert metric.team, "no hero/mow units resolved into a team"
    assert len(metric.team) <= 6, f"a Tacticus team is at most 5 heroes + 1 MoW: {metric.team}"
    assert not any(":" in name for name in metric.team), "a summon leaked into the team"


def test_preview_renders_a_real_board(timeline) -> None:
    model = PlaybackModel(timeline)
    svg = render_svg(model, model.duration / 2)
    assert svg.startswith("<svg")
    assert "data-unit=" in svg
    assert render_ascii(model, 0.0).count("@") > 0
