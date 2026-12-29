"""Shared synthetic fixtures.

Everything here is hand-built so the pure suite never needs the engine or a
replay corpus. Shapes mirror what a real capture produces.
"""

from __future__ import annotations

import pytest

from replay_fp.schema import Hex, Keyframe, Scene, Timeline, UnitSpec


def hero_spec() -> UnitSpec:
    return UnitSpec(
        unit_id="hero",
        static_unit_id="TauCrisis",
        team="player",
        unit_type="hero",
        max_hp=1000,
        initial_hp=1000,
        spawn=Hex(0, 0),
        footprint=[Hex(0, 0)],
    )


def grunt_spec() -> UnitSpec:
    return UnitSpec(
        unit_id="grunt",
        static_unit_id="GuildBoss9Npc1ThousPinkHorror:22",
        team="boss",
        unit_type="npc",
        max_hp=500,
        initial_hp=500,
        spawn=Hex(3, 3),
        footprint=[Hex(3, 3)],
    )


def boss_spec() -> UnitSpec:
    return UnitSpec(
        unit_id="boss_1",
        static_unit_id="GuildBoss11Boss1TauRiptide",
        team="boss",
        unit_type="boss",
        is_boss=True,
        max_hp=900000,
        spawn=Hex(3, 1),
        footprint=[Hex(3, 1), Hex(4, 1), Hex(3, 2), Hex(4, 2)],
    )


@pytest.fixture
def scene() -> Scene:
    return Scene(
        board_id="GB_Test_01",
        board_width=7,
        board_height=10,
        units=[hero_spec(), grunt_spec(), boss_spec()],
    )


@pytest.fixture
def timeline(scene: Scene) -> Timeline:
    """Two turns: hero moves twice, kills a grunt, and summons a drone."""
    keyframes = [
        Keyframe(seq=1, turn=1, kind="turn_start"),
        Keyframe(seq=2, turn=1, kind="move", actor="hero", data={"to": Hex(1, 0)}),
        Keyframe(
            seq=3,
            turn=1,
            kind="ability",
            actor="hero",
            data={"ability_id": "Fusion", "targets": ["grunt"]},
        ),
        Keyframe(
            seq=4,
            turn=1,
            kind="damage",
            actor="hero",
            target="grunt",
            data={"damage": 300, "final_damage": 300, "is_crit": False, "remaining_hp": 200},
        ),
        Keyframe(seq=5, turn=2, kind="turn_start"),
        Keyframe(seq=6, turn=2, kind="move", actor="hero", data={"to": Hex(2, 0)}),
        Keyframe(
            seq=7,
            turn=2,
            kind="damage",
            actor="hero",
            target="grunt",
            data={"damage": 400, "final_damage": 400, "is_crit": True, "remaining_hp": 0},
        ),
        Keyframe(
            seq=8,
            turn=2,
            kind="death",
            actor="hero",
            target="grunt",
            data={"victim": "grunt", "killer": "hero"},
        ),
        Keyframe(
            seq=9,
            turn=2,
            kind="spawn",
            actor="hero",
            target="hero:drone_1",
            data={
                "unit_id": "hero:drone_1",
                "team": "player",
                "unit_type": "summon",
                "max_hp": 250,
                "current_hp": 250,
                "at": Hex(2, 1),
            },
        ),
    ]
    return Timeline(source_replay="SYNTHETIC.txt", scene=scene, keyframes=keyframes)
