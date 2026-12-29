"""Asset binding: precedence, honest coverage, and useful failure."""

from __future__ import annotations

import json
from pathlib import Path

from replay_fp.assets import AssetManifest
from replay_fp.schema import Scene

_MANIFEST = {
    "placeholder": {"model": "placeholder://capsule", "label": "UNBOUND"},
    "bindings": [
        {"match": {"team": "player"}, "model": "grey/player.glb", "placeholder": True},
        {"match": {"unit_type": "boss"}, "model": "grey/boss.glb", "scale": 3.0, "placeholder": True},
        {"match": {"static_unit_id": "GuildBoss11Boss1TauRiptide"}, "model": "bosses/riptide.glb", "scale": 4.0},
        {"match": {"unit_id": "hero"}, "model": "heroes/crisis_unique.glb", "eye_height": 1.9},
    ],
}


def manifest() -> AssetManifest:
    return AssetManifest.from_dict(_MANIFEST)


def test_unit_id_beats_every_other_match(scene: Scene) -> None:
    hero = next(u for u in scene.units if u.unit_id == "hero")
    binding = manifest().resolve(hero)
    assert binding.model == "heroes/crisis_unique.glb"
    assert binding.eye_height == 1.9


def test_static_unit_id_beats_unit_type(scene: Scene) -> None:
    boss = next(u for u in scene.units if u.is_boss)
    binding = manifest().resolve(boss)
    assert binding.model == "bosses/riptide.glb"
    assert binding.scale == 4.0
    assert not binding.is_placeholder


def test_unmatched_unit_falls_through_to_the_placeholder(scene: Scene) -> None:
    grunt = next(u for u in scene.units if u.unit_id == "grunt")
    binding = manifest().resolve(grunt)
    assert binding.is_placeholder
    assert binding.label == "UNBOUND"


def test_greybox_bindings_render_but_still_report_as_unmade_art(scene: Scene) -> None:
    """A stand-in that quietly counted as 'bound' would hide the real backlog."""
    bound = AssetManifest.from_dict(
        {"bindings": [{"match": {"team": "boss"}, "model": "grey/x.glb", "placeholder": True}]}
    )
    grunt = next(u for u in scene.units if u.unit_id == "grunt")
    binding = bound.resolve(grunt)
    assert binding.model == "grey/x.glb"
    assert binding.is_placeholder
    assert grunt in bound.unbound(scene)


def test_unbound_lists_exactly_the_art_still_needed(scene: Scene) -> None:
    unbound_ids = {u.unit_id for u in manifest().unbound(scene)}
    assert unbound_ids == {"grunt"}


def test_coverage_counts_only_real_art(scene: Scene) -> None:
    assert manifest().coverage(scene) == 2 / 3
    assert AssetManifest().coverage(Scene()) == 1.0


def test_empty_manifest_still_resolves_everything(scene: Scene) -> None:
    empty = AssetManifest()
    assert all(empty.resolve(u).is_placeholder for u in scene.units)


def test_bindings_without_a_match_clause_are_ignored() -> None:
    loose = AssetManifest.from_dict({"bindings": [{"model": "nope.glb"}]})
    assert loose._rules == []


def test_missing_files_separates_unbound_from_absent(tmp_path: Path) -> None:
    (tmp_path / "bosses").mkdir()
    (tmp_path / "bosses" / "riptide.glb").write_bytes(b"")
    missing = manifest().missing_files(tmp_path)
    assert "bosses/riptide.glb" not in missing
    assert "heroes/crisis_unique.glb" in missing
    # Renderer primitives are never looked up on disk.
    assert not any("://" in m for m in missing)


def test_manifest_loads_from_disk(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(_MANIFEST), encoding="utf-8")
    assert AssetManifest.load(path).placeholder.label == "UNBOUND"


def test_shipped_manifest_is_valid_and_covers_the_greybox() -> None:
    shipped = AssetManifest.load(Path(__file__).resolve().parents[1] / "bindings/manifest.json")
    scene = Scene(units=[])
    assert shipped.placeholder.model
    assert shipped.missing_files("/nonexistent") == []  # all primitives
    assert shipped.coverage(scene) == 1.0


def test_art_key_collapses_instance_suffixes(scene: Scene) -> None:
    """A backlog counts models to make, not combatants on the board."""
    from replay_fp.assets import art_key
    from replay_fp.schema import UnitSpec

    instances = [
        UnitSpec(unit_id="a", static_unit_id="AdmecBelisarius:spawned_184"),
        UnitSpec(unit_id="b", static_unit_id="AdmecBelisarius:spawned_186"),
        UnitSpec(unit_id="c", static_unit_id="AdmecBelisarius"),
    ]
    assert {art_key(u) for u in instances} == {"AdmecBelisarius"}


def test_art_key_falls_back_to_unit_id() -> None:
    from replay_fp.assets import art_key
    from replay_fp.schema import UnitSpec

    assert art_key(UnitSpec(unit_id="hero:spawned_9")) == "hero"
    assert art_key(UnitSpec(unit_id="")) == ""


def test_unresolved_units_are_not_art_backlog() -> None:
    """Converter gaps must not masquerade as models you have to sculpt."""
    from replay_fp.assets import is_unresolved
    from replay_fp.schema import UnitSpec

    assert is_unresolved(UnitSpec(unit_id="unknown_entity_88"))
    assert is_unresolved(UnitSpec(unit_id="spawned:170"))
    assert not is_unresolved(UnitSpec(unit_id="tauCrisis"))
    assert not is_unresolved(UnitSpec(unit_id="hero:spawned_9", static_unit_id="TauCrisis"))
    # A named unit is real art even if its id looks synthetic.
    assert not is_unresolved(UnitSpec(unit_id="unknown_entity_5", static_unit_id="Poxwalker"))
