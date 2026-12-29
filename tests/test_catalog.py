"""The adventure hall: scoring, ranking and grouping — all derived, all pure."""

from __future__ import annotations

import pytest

from replay_fp.catalog import (
    Catalog,
    TEAM_UNIT_TYPES,
    boss_family,
    measure,
    team_hash,
)
from replay_fp.schema import Hex, Keyframe, Scene, Timeline, UnitSpec


def _unit(uid: str, static: str, team: str, kind: str, hp: int = 1000) -> UnitSpec:
    return UnitSpec(
        unit_id=uid,
        static_unit_id=static,
        team=team,
        unit_type=kind,
        is_boss=kind == "boss",
        max_hp=hp,
        initial_hp=hp,
        spawn=Hex(0, 0),
        footprint=[Hex(0, 0)],
    )


def _replay(
    stem: str,
    board: str,
    *,
    dealt: int,
    taken: int = 0,
    boss_remaining: int | None = None,
    heroes: tuple[str, ...] = ("tauCrisis", "ultraCalgar"),
    boss: str = "GuildBoss11Boss1TauRiptide",
) -> Timeline:
    units = [_unit(h, h, "player", "hero") for h in heroes]
    # Summons are named after their summoner and must NOT enter the team hash.
    units.append(_unit(f"{heroes[0]}:spawned_1", f"{heroes[0]}:spawned_1", "player", "summon"))
    units.append(_unit("boss_1", boss, "boss", "boss", hp=500_000))
    units.append(_unit("npc_1", "GuildBoss11Npc1", "boss", "npc"))

    keyframes = [
        Keyframe(seq=1, turn=1, kind="turn_start"),
        Keyframe(
            seq=2,
            turn=1,
            kind="damage",
            actor=heroes[0],
            target="boss_1",
            data={"final_damage": dealt, "remaining_hp": boss_remaining},
        ),
        Keyframe(
            seq=3,
            turn=1,
            kind="damage",
            actor="boss_1",
            target=heroes[0],
            data={"final_damage": taken, "remaining_hp": 0},
        ),
        Keyframe(seq=4, turn=2, kind="turn_start"),
        Keyframe(seq=5, turn=2, kind="death", actor="boss_1", target=heroes[0],
                 data={"victim": heroes[0], "killer": "boss_1"}),
        Keyframe(seq=6, turn=2, kind="death", actor=heroes[0], target="npc_1",
                 data={"victim": "npc_1", "killer": heroes[0]}),
    ]
    return Timeline(
        source_replay=f"{stem}.txt",
        scene=Scene(board_id=board, board_width=7, board_height=10, units=units),
        keyframes=keyframes,
    )


# --- scoring ---------------------------------------------------------------


def test_damage_is_attributed_by_actor_team() -> None:
    """A replay's damage events include the boss hitting you."""
    metric = measure(_replay("R1", "GB_Riptide_01", dealt=1000, taken=250))
    assert metric.damage_dealt == 1000
    assert metric.damage_taken == 250


def test_team_excludes_summons() -> None:
    """Summons carry their summoner's name; counting them corrupts the hash."""
    metric = measure(_replay("R1", "GB_Riptide_01", dealt=1))
    assert metric.team == ["tauCrisis", "ultraCalgar"]
    assert "spawned" not in "".join(metric.team)


def test_team_includes_machines_of_war() -> None:
    assert "mow" in TEAM_UNIT_TYPES
    timeline = _replay("R1", "GB_Riptide_01", dealt=1)
    timeline.scene.units.append(_unit("votanMemnyr", "votanMemnyr", "player", "mow"))
    assert "votanMemnyr" in measure(timeline).team


def test_team_hash_is_order_independent_and_stable() -> None:
    assert team_hash(["a", "b"]) == team_hash(["b", "a"])
    assert team_hash(["a", "b"]) != team_hash(["a", "c"])
    assert len(team_hash(["a"])) == 12


def test_losses_count_only_real_team_members() -> None:
    metric = measure(_replay("R1", "GB_Riptide_01", dealt=1))
    assert metric.player_losses == 1
    assert metric.enemies_killed == 1


def test_boss_hp_tracks_the_last_hit_on_the_boss() -> None:
    metric = measure(_replay("R1", "GB_Riptide_01", dealt=9, boss_remaining=1234))
    assert metric.boss_hp_remaining == 1234
    assert not metric.cleared


def test_cleared_when_the_boss_ends_at_zero() -> None:
    assert measure(_replay("R1", "GB_Riptide_01", dealt=9, boss_remaining=0)).cleared


def test_damage_per_turn_is_safe_on_an_empty_timeline() -> None:
    assert measure(Timeline()).damage_per_turn == 0.0


def test_boss_family_groups_mini_bosses_with_their_raid() -> None:
    assert boss_family("GuildBoss9Boss1ThousMagnus") == "GuildBoss9"
    assert boss_family("GuildBoss9MiniBoss2ThousInfernalMaster") == "GuildBoss9"
    assert boss_family("tauCrisis") is None
    assert boss_family(None) is None


# --- the hall --------------------------------------------------------------


@pytest.fixture
def catalog() -> Catalog:
    return Catalog.from_timelines(
        [
            _replay("R1", "GB_Riptide_01", dealt=900),
            _replay("R2", "GB_Riptide_01", dealt=1500),
            _replay("R3", "GB_Riptide_01", dealt=300, heroes=("bloodDante", "ultraCalgar")),
            _replay("R4", "GB_Magnus_03", dealt=2000, boss="GuildBoss9Boss1ThousMagnus"),
            _replay(
                "R5",
                "GB_Magnus_support_05",
                dealt=100,
                boss="GuildBoss9MiniBoss2ThousInfernalMaster",
            ),
        ]
    )


def test_encounters_group_by_board_and_rank_within(catalog: Catalog) -> None:
    encounters = {e.board_id: e for e in catalog.encounters()}
    riptide = encounters["GB_Riptide_01"]
    assert riptide.attempts == 3
    assert [r.stem for r in riptide.replays] == ["R2", "R1", "R3"]
    assert riptide.best.damage_dealt == 1500


def test_encounters_are_ordered_by_their_best_attempt(catalog: Catalog) -> None:
    assert [e.board_id for e in catalog.encounters()][0] == "GB_Magnus_03"


def test_families_put_a_raid_and_its_support_boards_together(catalog: Catalog) -> None:
    families = catalog.families()
    assert {e.board_id for e in families["GuildBoss9"]} == {
        "GB_Magnus_03",
        "GB_Magnus_support_05",
    }
    assert {e.board_id for e in families["GuildBoss11"]} == {"GB_Riptide_01"}


def test_top_replays_can_be_filtered_to_one_encounter(catalog: Catalog) -> None:
    assert [r.stem for r in catalog.top_replays(limit=2)] == ["R4", "R2"]
    scoped = catalog.top_replays(limit=5, board_id="GB_Riptide_01")
    assert [r.stem for r in scoped] == ["R2", "R1", "R3"]


def test_top_teams_aggregate_across_attempts(catalog: Catalog) -> None:
    standings = {s.team_hash: s for s in catalog.top_teams()}
    crisis = next(s for s in standings.values() if "tauCrisis" in s.team)
    assert crisis.attempts == 4
    assert crisis.best_damage == 2000
    assert crisis.best_replay == "R4"
    assert crisis.average_damage == pytest.approx((900 + 1500 + 2000 + 100) / 4)


def test_top_teams_records_which_boards_a_team_was_used_on(catalog: Catalog) -> None:
    crisis = next(s for s in catalog.top_teams() if "tauCrisis" in s.team)
    assert crisis.boards == ["GB_Magnus_03", "GB_Magnus_support_05", "GB_Riptide_01"]


def test_distinct_compositions_rank_separately(catalog: Catalog) -> None:
    teams = catalog.top_teams()
    assert len(teams) == 2
    assert teams[0].best_damage >= teams[1].best_damage


def test_top_teams_respects_the_limit(catalog: Catalog) -> None:
    assert len(catalog.top_teams(limit=1)) == 1


def test_empty_catalog_is_harmless() -> None:
    empty = Catalog()
    assert empty.encounters() == []
    assert empty.top_teams() == []
    assert empty.to_dict()["encounters"] == []


def test_catalog_serialises_for_the_hall(catalog: Catalog) -> None:
    payload = catalog.to_dict()
    assert payload["version"] == 1
    assert len(payload["encounters"]) == 3
    assert set(payload["families"]) == {"GuildBoss9", "GuildBoss11"}
    best = payload["encounters"][0]
    assert best["best_damage"] == 2000
    assert "damage_per_turn" in best["replays"][0]
