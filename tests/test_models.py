"""The baked model library, and how the exporter uses it.

The read side must work with no game build and no UnityPy, because that is the
whole point of baking. These tests build a library by hand and never touch the
game files.
"""

from __future__ import annotations

import json
from pathlib import Path

from replay_fp.assets import AssetManifest
from replay_fp.export import build_bundle, build_hall
from replay_fp.models import MODEL_SCHEME, ModelLibrary
from replay_fp.schema import Timeline
from replay_fp.unitmesh import Geometry, Part, pack_parts


def _library(tmp_path: Path, *, with_mesh: bool = True) -> Path:
    root = tmp_path / "models"
    root.mkdir()
    geometry = Geometry(
        positions=(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 0.0),
        normals=(0.0, 1.0, 0.0) * 3,
        uvs=(0.0, 0.0, 1.0, 0.0, 0.0, 1.0),
        indices=(0, 1, 2),
    )
    if with_mesh:
        (root / "tauta_crisis_01.mesh").write_bytes(
            pack_parts([Part("body_mesh", geometry, "tauta_crisis_01_mid_basecolor")])
        )
    (root / "index.json").write_text(
        json.dumps(
            {
                "version": 1,
                "models": {
                    "tauta_crisis_01": {
                        "file": "tauta_crisis_01.mesh",
                        "height": 3.48,
                        "extent_height": 3.79,
                        "radius": 0.98,
                        "parts": [
                            {
                                "name": "body_mesh",
                                "vertex_count": 3,
                                "index_count": 3,
                                "texture": "tauta_crisis_01_mid_basecolor",
                            }
                        ],
                    }
                },
                "bindings": {
                    "TauCrisis": {"slug": "tauta_crisis_01", "source": "avatar"},
                    # Two identities sharing one mesh is the normal case.
                    "GuildBoss11Npc1TauCrisis": {
                        "slug": "tauta_crisis_01",
                        "source": "avatar-via-role-strip",
                    },
                },
                "unresolved": ["GuildBoss7Npc3AstraVoxcaster"],
            }
        ),
        encoding="utf-8",
    )
    return root


def test_a_missing_library_is_none_rather_than_an_error(tmp_path: Path) -> None:
    """No game build, no bake — playback must still run on grey boxes."""
    assert ModelLibrary.load(tmp_path / "nothing") is None


def test_the_library_reads_without_unitypy_or_the_game_build(tmp_path: Path) -> None:
    library = ModelLibrary.load(_library(tmp_path))
    assert library is not None
    assert len(library) == 1
    entry = library.entry("tauta_crisis_01")
    assert entry is not None
    assert entry.height == 3.48
    assert entry.model_uri == f"{MODEL_SCHEME}tauta_crisis_01"


def test_several_identities_can_share_one_mesh(tmp_path: Path) -> None:
    library = ModelLibrary.load(_library(tmp_path))
    assert library is not None
    assert library.for_art_key("TauCrisis") is library.for_art_key("GuildBoss11Npc1TauCrisis")
    assert library.for_art_key("neverHeardOfIt") is None


def test_an_index_entry_without_its_buffer_is_reported(tmp_path: Path) -> None:
    """"Baked but the file is gone" and "never baked" fail identically at runtime."""
    library = ModelLibrary.load(_library(tmp_path, with_mesh=False))
    assert library is not None
    assert library.missing_files() == ["tauta_crisis_01.mesh"]


def test_unresolved_identities_survive_into_the_index(tmp_path: Path) -> None:
    library = ModelLibrary.load(_library(tmp_path))
    assert library is not None
    assert library.unresolved == ["GuildBoss7Npc3AstraVoxcaster"]


# --------------------------------------------------------------------------
# how the exporter applies it
# --------------------------------------------------------------------------


def _bundle(timeline: Timeline, tmp_path: Path, manifest: AssetManifest | None):
    return build_bundle(
        timeline, manifest=manifest, models=ModelLibrary.load(_library(tmp_path))
    )


def test_a_placeholder_is_upgraded_to_the_extracted_model(
    timeline: Timeline, tmp_path: Path
) -> None:
    manifest = AssetManifest.from_dict(
        {
            "placeholder": {"model": "placeholder://capsule"},
            "bindings": [
                {"match": {"team": "player"}, "model": "grey/box.glb", "placeholder": True}
            ],
        }
    )
    bundle = _bundle(timeline, tmp_path, manifest)
    hero = next(u for u in bundle["units"] if u["static_id"] == "TauCrisis")
    assert hero["art"]["model"] == f"{MODEL_SCHEME}tauta_crisis_01"
    assert hero["art"]["is_placeholder"] is False
    # Eye height comes off the mesh, not the manifest's guess.
    assert hero["art"]["eye_height"] == round(3.48 * 0.93, 3)


def test_a_deliberate_manifest_binding_is_never_overridden(
    timeline: Timeline, tmp_path: Path
) -> None:
    """A hand-written binding is somebody's decision; silently replacing it
    would make the manifest a liar about what the renderer will show."""
    manifest = AssetManifest.from_dict(
        {
            "placeholder": {"model": "placeholder://capsule"},
            "bindings": [{"match": {"static_unit_id": "TauCrisis"}, "model": "mine/custom.glb"}],
        }
    )
    bundle = _bundle(timeline, tmp_path, manifest)
    hero = next(u for u in bundle["units"] if u["static_id"] == "TauCrisis")
    assert hero["art"]["model"] == "mine/custom.glb"


def test_the_bundle_ships_only_the_models_it_references(
    timeline: Timeline, tmp_path: Path
) -> None:
    manifest = AssetManifest.from_dict({"placeholder": {"model": "placeholder://capsule"}})
    bundle = _bundle(timeline, tmp_path, manifest)
    entries = bundle["models"]["entries"]
    assert set(entries) <= {"tauta_crisis_01"}
    for entry in entries.values():
        assert entry["parts"][0]["vertex_count"] == 3


def test_no_library_leaves_every_unit_on_its_placeholder(timeline: Timeline) -> None:
    manifest = AssetManifest.from_dict({"placeholder": {"model": "placeholder://capsule"}})
    bundle = build_bundle(timeline, manifest=manifest, models=None)
    assert bundle["models"] == {"dir": None, "entries": {}}
    assert all(u["art"]["is_placeholder"] for u in bundle["units"])


# --------------------------------------------------------------------------
# the hall: joining scored attempts to the bundles that were baked
# --------------------------------------------------------------------------


class _FakeCatalog:
    """Stands in for `Catalog`, whose scoring is tested in test_catalog.py."""

    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def to_dict(self) -> dict:
        return json.loads(json.dumps(self._payload))


def _catalog(*stems: str) -> _FakeCatalog:
    return _FakeCatalog(
        {
            "encounters": [
                {
                    "board_id": f"GB_{stem}",
                    "replays": [{"stem": stem, "damage_dealt": 100}],
                }
                for stem in stems
            ],
            "families": {"GuildBoss11": []},
        }
    )


def _entry(stem: str) -> dict:
    return {"stem": stem, "bundle": f"{stem}.json", "duration": 42.0, "units": 7}


def test_the_hall_tells_the_selector_which_file_to_load() -> None:
    """`catalog.py` scores attempts and has no idea where a bundle was written.

    Joining here keeps bundle naming in one place instead of two that can
    drift apart.
    """
    hall = build_hall([_entry("REPLAY1")], _catalog("REPLAY1"))
    replay = hall["encounters"][0]["replays"][0]
    assert replay["bundle"] == "REPLAY1.json"
    assert replay["duration"] == 42.0
    assert replay["units"] == 7
    assert hall["dir"] == "replays"


def test_an_attempt_with_no_bundle_is_not_offered() -> None:
    """Selecting a row whose file was never written is a dead end in the UI."""
    hall = build_hall([_entry("REPLAY1")], _catalog("REPLAY1", "REPLAY2"))
    stems = [r["stem"] for e in hall["encounters"] for r in e["replays"]]
    assert stems == ["REPLAY1"]


def test_an_encounter_left_with_no_playable_attempt_disappears() -> None:
    hall = build_hall([], _catalog("REPLAY1"))
    assert hall["encounters"] == []


def test_the_default_opens_on_the_hardest_hitting_attempt() -> None:
    """Same order the in-game list uses, so the opening fight is the top row."""
    catalog = _FakeCatalog(
        {
            "encounters": [
                {"board_id": "GB_A", "replays": [{"stem": "A", "damage_dealt": 100}]},
                {"board_id": "GB_B", "replays": [{"stem": "B", "damage_dealt": 900}]},
            ]
        }
    )
    assert build_hall([_entry("A"), _entry("B")], catalog)["default"] == "B"


def test_an_explicit_default_wins_over_the_best_run() -> None:
    chosen = build_hall([_entry("A"), _entry("B")], _catalog("A", "B"), default="B")
    assert chosen["default"] == "B"


def test_the_default_is_never_an_unbaked_replay() -> None:
    """Opening on a row the selector filtered out is an instant dead end."""
    catalog = _FakeCatalog(
        {
            "encounters": [
                {"board_id": "GB_A", "replays": [{"stem": "A", "damage_dealt": 100}]},
                {"board_id": "GB_B", "replays": [{"stem": "B", "damage_dealt": 900}]},
            ]
        }
    )
    assert build_hall([_entry("A")], catalog)["default"] == "A"


def test_an_empty_bake_yields_a_hall_with_no_default() -> None:
    assert build_hall([], _catalog())["default"] is None
