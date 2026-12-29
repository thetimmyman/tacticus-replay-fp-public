"""The bundle is the renderer's whole world — anything missing is invisible."""

from __future__ import annotations

import json

import pytest

from replay_fp.assets import AssetManifest
from replay_fp.clock import Pacing
from replay_fp.export import BUNDLE_VERSION, build_bundle, write_bundle
from replay_fp.schema import Timeline
from replay_fp.tracks import PlaybackModel


@pytest.fixture
def bundle(timeline: Timeline) -> dict:
    return build_bundle(timeline, pacing=Pacing(turn_gap=1.0, move=1.0, ability=1.0))


def test_bundle_header(bundle: dict, timeline: Timeline) -> None:
    assert bundle["version"] == BUNDLE_VERSION
    assert bundle["source"] == "SYNTHETIC.txt"
    board = bundle["board"]
    assert (board["id"], board["width"], board["height"]) == ("GB_Test_01", 7, 10)
    # The synthetic board is not in the extracted library, so it stays flat.
    assert board["terrain_source"] == "none"
    assert bundle["duration"] > 0


def test_hex_convention_is_stated_not_assumed(bundle: dict) -> None:
    """A renderer that guesses even-q vs odd-q is off by a row on half the map."""
    assert bundle["hex"]["layout"] == "even-q flat-top"
    assert bundle["hex"]["size"] > 0
    assert bundle["hex"]["elevation_step"] > 0


def test_every_unit_is_exported(bundle: dict, timeline: Timeline) -> None:
    model = PlaybackModel(timeline, Pacing(turn_gap=1.0, move=1.0, ability=1.0))
    assert {u["id"] for u in bundle["units"]} == set(model.tracks)


def test_moves_carry_endpoints_and_kind(bundle: dict) -> None:
    hero = next(u for u in bundle["units"] if u["id"] == "hero")
    assert len(hero["moves"]) == 2
    first = hero["moves"][0]
    assert first["from"] == {"q": 0, "r": 0}
    assert first["to"] == {"q": 1, "r": 0}
    assert first["kind"] == "move"
    assert first["t1"] > first["t0"]


def test_respawns_are_marked_so_the_renderer_pops_them(bundle: dict) -> None:
    drone = next(u for u in bundle["units"] if u["id"] == "hero:drone_1")
    spawn_moves = [m for m in drone["moves"] if m["kind"] == "spawn"]
    assert spawn_moves, "spawn relocation missing — the drone would render at the wrong hex"
    assert spawn_moves[0]["t0"] == spawn_moves[0]["t1"]


def test_multi_tile_footprints_survive(bundle: dict) -> None:
    boss = next(u for u in bundle["units"] if u["is_boss"])
    assert len(boss["footprint"]) == 4
    assert {"q": 4, "r": 2} in boss["footprint"]


def test_hp_is_exported_as_a_step_series(bundle: dict) -> None:
    grunt = next(u for u in bundle["units"] if u["id"] == "grunt")
    assert grunt["hp"] == sorted(grunt["hp"])
    assert [hp for _, hp in grunt["hp"]] == [200, 0]
    assert grunt["death_t"] is not None


def test_lifespans_are_exported(bundle: dict) -> None:
    drone = next(u for u in bundle["units"] if u["id"] == "hero:drone_1")
    assert drone["spawn_t"] > 0
    assert drone["death_t"] is None


def test_beats_are_a_shot_list(bundle: dict) -> None:
    """A director camera is `look at beats[i].actor` — keep them exportable."""
    assert bundle["beats"]
    for beat in bundle["beats"]:
        assert beat["t1"] >= beat["t0"]
        assert "actor" in beat and "turn" in beat
    assert [b["i"] for b in bundle["beats"]] == sorted(b["i"] for b in bundle["beats"])


def test_art_is_resolved_so_the_renderer_never_rebinds(timeline: Timeline) -> None:
    manifest = AssetManifest.from_dict(
        {
            "placeholder": {"model": "placeholder://capsule"},
            "bindings": [{"match": {"unit_id": "hero"}, "model": "heroes/x.glb", "scale": 2.0}],
        }
    )
    bundle = build_bundle(timeline, manifest=manifest)
    hero = next(u for u in bundle["units"] if u["id"] == "hero")
    other = next(u for u in bundle["units"] if u["id"] == "grunt")
    assert hero["art"]["model"] == "heroes/x.glb"
    assert hero["art"]["scale"] == 2.0
    assert other["art"]["is_placeholder"] is True


def test_art_is_null_without_a_manifest(bundle: dict) -> None:
    assert all(u["art"] is None for u in bundle["units"])


def test_bundle_is_json_serialisable_and_deterministic(bundle: dict, tmp_path) -> None:
    path = write_bundle(bundle, tmp_path / "b.json")
    first = path.read_bytes()
    write_bundle(bundle, path)
    assert path.read_bytes() == first
    assert json.loads(first)["version"] == BUNDLE_VERSION


def test_empty_timeline_still_produces_a_valid_bundle() -> None:
    bundle = build_bundle(Timeline())
    assert bundle["units"] == []
    assert bundle["beats"] == []
    assert bundle["duration"] == 0


# --- terrain ----------------------------------------------------------------


def _board_library():
    from replay_fp.boards import BoardLibrary

    centers = [[0.0, 0.0, q, r, (q + r) % 3] for r in range(10) for q in range(7)]
    return BoardLibrary.from_payload(
        {
            "projection_constants": {
                "elevation_pixels": 22.0,
                "hex_world_radius": 2.0,
                "profiles": {
                    "10": {
                        "name": "guild-raid-7x10",
                        "camera_y": 273.0,
                        "camera_z": -113.4,
                        "vertical_scale": 0.9608,
                    }
                },
            },
            "boards": {
                "GB_Test_01": {
                    "layout": {
                        "centers": centers,
                        "logical_width": 7,
                        "logical_height": 10,
                        "hex_width": 184.504505,
                        "projection_profile": "guild-raid-7x10",
                    }
                }
            },
        }
    )


def test_terrain_is_baked_when_geometry_exists(timeline: Timeline) -> None:
    board = build_bundle(timeline, boards=_board_library())["board"]
    assert board["terrain_source"] == "board-data"
    assert len(board["elevations"]) == 7 * 10
    assert board["levels"] == [0, 1, 2]
    assert board["dimension_mismatch"] is False


def test_hex_scale_follows_the_game_not_a_guess(timeline: Timeline) -> None:
    """Elevation comes from the camera model, not the horizontal pixel scale."""
    bundle = build_bundle(timeline, boards=_board_library())
    assert bundle["hex"]["size"] == 2.0
    assert bundle["hex"]["elevation_step"] == pytest.approx(1.294, abs=0.002)


def test_board_without_geometry_stays_flat_but_valid(timeline: Timeline) -> None:
    from replay_fp.boards import BoardLibrary

    board = build_bundle(timeline, boards=BoardLibrary({}))["board"]
    assert board["terrain_source"] == "none"
    assert board["elevations"] == []
    assert board["width"] == 7 and board["height"] == 10


def test_dimension_disagreement_is_flagged_not_hidden(timeline: Timeline) -> None:
    """Extracted geometry wins on shape, but the conflict must be visible."""
    timeline.scene.board_height = 9
    board = build_bundle(timeline, boards=_board_library())["board"]
    assert board["dimension_mismatch"] is True
    assert board["replay_dimensions"] == [7, 9]
    assert board["height"] == 10, "extracted geometry should win"


def test_explicit_hex_size_overrides_geometry(timeline: Timeline) -> None:
    bundle = build_bundle(timeline, boards=_board_library(), hex_size=5.0)
    assert bundle["hex"]["size"] == 5.0
