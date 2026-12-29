"""Pure reduction tests.

These run everywhere — no engine, no replay corpus, no network. The synthetic
events below mirror the real OracleTrace shapes observed from a live capture.
"""

from __future__ import annotations

import json

from replay_fp.schema import Hex, Timeline
from replay_fp.timeline import reduce_events, to_json


def _events() -> list[dict]:
    return [
        {
            "oracle_type": "oracle_header",
            "board_id": "GB_Khaine_03",
            "board_width": 7,
            "board_height": 10,
            "scenario_id": "gb9",
            "seed": 1234,
            "boss_tier": 4,
            "player_spawn_positions": [{"q": 0, "r": 0}],
        },
        {"seq": 1, "turn": 1, "type": "turn_start", "phase": "combat"},
        {
            "seq": 41,
            "turn": 1,
            "type": "action_executed",
            "phase": "combat",
            "source_id": "tauCrisis",
            "payload": {"action_type": "move", "position": {"q": 2, "r": 4}},
        },
        {
            "seq": 42,
            "turn": 1,
            "type": "action_executed",
            "phase": "combat",
            "source_id": "tauCrisis",
            "payload": {
                "action_type": "ability",
                "ability_id": "EarlyWarningOverride",
                "targets": ["tauCrisis"],
            },
        },
        {
            "seq": 153,
            "turn": 1,
            "type": "damage_applied",
            "phase": "combat",
            "source_id": "tauCrisis",
            "target_id": "unknown_entity_88",
            "payload": {
                "damage": 3510,
                "final_damage": 3510,
                "is_crit": False,
                "damage_breakdown": {"remaining_hp": 0, "was_overkill": False},
            },
        },
        {
            "seq": 160,
            "turn": 1,
            "type": "unit_died",
            "phase": "combat",
            "source_id": "tauCrisis",
            "target_id": "unknown_entity_88",
            "payload": {"lifecycle_event": "died"},
        },
        {
            "seq": 47,
            "turn": 1,
            "type": "unit_spawned",
            "phase": "combat",
            "source_id": "tauCrisis",
            "target_id": "tauCrisis:spawned_146",
            "payload": {
                "unit_id": "tauCrisis:spawned_146",
                "current_hp": 5220,
                "max_hp": 5220,
                "position": {"q": 3, "r": 4},
                "team": "player",
                "unit_type": "summon",
            },
        },
        # Noise the reduction must ignore.
        {"seq": 200, "turn": 2, "type": None, "oracle_type": "oracle_meta"},
        {"seq": 201, "turn": 2, "type": "effect_applied", "payload": {"effect": "shield"}},
    ]


def _entity_map() -> dict:
    return {
        "84": {
            "unit_id": "unknown_entity_84",
            "static_unit_id": "GuildBoss9Npc1ThousPinkHorror:22",
            "team": "boss",
            "unit_type": "npc",
            "is_boss": False,
            "initial_hp": 3510,
            "max_hp": 3510,
            "attack": 844,
            "position": {"q": 2, "r": 7},
            "occupied_tiles": [{"q": 2, "r": 7}],
            "footprint_orientation": 0,
        },
        "99": {
            "unit_id": "boss_1",
            "team": "boss",
            "unit_type": "boss",
            "is_boss": True,
            "max_hp": 900000,
            "position": {"q": 3, "r": 1},
            "occupied_tiles": [
                {"q": 3, "r": 1},
                {"q": 4, "r": 1},
                {"q": 3, "r": 2},
                {"q": 4, "r": 2},
            ],
        },
    }


def test_scene_is_extracted_from_header_and_entity_map() -> None:
    scene = reduce_events(_events(), _entity_map()).scene
    assert scene.board_id == "GB_Khaine_03"
    assert (scene.board_width, scene.board_height) == (7, 10)
    assert scene.scenario_id == "gb9"
    assert [u.unit_id for u in scene.units] == ["boss_1", "unknown_entity_84"]


def test_multi_tile_boss_keeps_its_footprint() -> None:
    """A 4-hex boss is the whole reason this is worth rendering in 3D."""
    scene = reduce_events(_events(), _entity_map()).scene
    boss = next(u for u in scene.units if u.is_boss)
    assert len(boss.footprint) == 4
    assert Hex(4, 2) in boss.footprint
    assert boss.spawn == Hex(3, 1)


def test_move_carries_destination_hex() -> None:
    timeline = reduce_events(_events())
    move = timeline.of_kind("move")[0]
    assert move.actor == "tauCrisis"
    assert move.data["to"] == Hex(2, 4)


def test_ability_targets_are_passed_through_resolved() -> None:
    ability = reduce_events(_events()).of_kind("ability")[0]
    assert ability.data["ability_id"] == "EarlyWarningOverride"
    assert ability.data["targets"] == ["tauCrisis"]


def test_death_renames_killer_and_victim() -> None:
    """Upstream, unit_died source=KILLER and target=VICTIM. Never re-derive it."""
    death = reduce_events(_events()).of_kind("death")[0]
    assert death.data["victim"] == "unknown_entity_88"
    assert death.data["killer"] == "tauCrisis"


def test_damage_is_flattened_for_the_renderer() -> None:
    damage = reduce_events(_events()).of_kind("damage")[0]
    assert damage.data["final_damage"] == 3510
    assert damage.data["is_crit"] is False
    assert damage.data["remaining_hp"] == 0


def test_spawn_carries_position_and_team() -> None:
    spawn = reduce_events(_events()).of_kind("spawn")[0]
    assert spawn.data["at"] == Hex(3, 4)
    assert spawn.data["unit_type"] == "summon"


def test_untyped_events_are_dropped_and_keyframes_are_seq_ordered() -> None:
    timeline = reduce_events(_events())
    seqs = [kf.seq for kf in timeline.keyframes]
    assert seqs == sorted(seqs)
    assert all(kf.kind for kf in timeline.keyframes)
    assert timeline.stats["by_kind"]["move"] == 1
    assert timeline.stats["events_in"] == len(_events())


def test_timeline_serialises_to_json() -> None:
    payload = json.loads(to_json(reduce_events(_events(), _entity_map())))
    assert payload["schema_version"] == 1
    assert payload["scene"]["board_id"] == "GB_Khaine_03"
    move = next(kf for kf in payload["keyframes"] if kf["kind"] == "move")
    assert move["data"]["to"] == {"q": 2, "r": 4}


def test_json_round_trip_is_lossless() -> None:
    """A timeline read from disk must be indistinguishable from a fresh one.

    Renderers only ever see the JSON, so any field that survives `to_json` but
    not `from_dict` is a bug the renderer discovers at runtime, not here.
    """
    original = reduce_events(_events(), _entity_map())
    revived = Timeline.from_dict(json.loads(to_json(original)))

    assert revived.scene == original.scene
    assert revived.keyframes == original.keyframes
    assert revived.stats == original.stats
    assert revived.schema_version == original.schema_version


def test_round_trip_revives_hexes_not_dicts() -> None:
    """`Hex` in keyframe data must come back typed — renderers rely on it."""
    revived = Timeline.from_dict(json.loads(to_json(reduce_events(_events()))))
    assert revived.of_kind("move")[0].data["to"] == Hex(2, 4)
    assert isinstance(revived.of_kind("spawn")[0].data["at"], Hex)


def test_round_trip_preserves_multi_tile_footprints() -> None:
    revived = Timeline.from_dict(json.loads(to_json(reduce_events(_events(), _entity_map()))))
    boss = next(u for u in revived.scene.units if u.is_boss)
    assert boss.footprint == [Hex(3, 1), Hex(4, 1), Hex(3, 2), Hex(4, 2)]
    assert boss.spawn == Hex(3, 1)


def test_round_trip_survives_an_empty_timeline() -> None:
    revived = Timeline.from_dict(json.loads(to_json(Timeline())))
    assert revived.keyframes == []
    assert revived.scene.units == []
