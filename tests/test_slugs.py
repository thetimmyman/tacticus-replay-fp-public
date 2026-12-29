"""Unit identity -> asset slug: authoritative first, and never invented.

The strategies here reconstruct a mapping the game keeps in compiled code, so
the tests care less about "does it find a slug" than about *which* rule found
it and whether it refuses to answer when it should.
"""

from __future__ import annotations

from replay_fp.slugs import (
    SUMMON_SUFFIX,
    SlugResolver,
    avatar_map,
    faction_prefixes,
    guild_raid_unit_map,
    summon_map,
)

# A slice of the shipped avatar table, keeping every naming quirk that matters:
# the faction prefix changing (eldar->aelda, tau->tauta, orks->orkss) and
# staying the same (thous, darka).
_AVATARS = {
    "orksWarboss": "orkss_warboss_01",
    "orksNob": "orkss_nob_01",
    "eldarAutarch": "aelda_autarch_01",
    "tauCrisis": "tauta_crisis_01",
    "thousSorcerer": "thous_sorcerer_01",
    "thousInfernalMaster": "thous_infernal_01",
    "darkaHellblaster": "darka_hellblaster_01",
    "ultraCalgar": "ultra_calgar_01",
    # Needed for the single-token scan to know `death` is a faction at all —
    # the scan can only propose prefixes the table has taught it.
    "deathCrawler": "death_crawler_01",
}

_AVAILABLE = [
    "orkss_warboss_01",
    "orkss_nob_01",
    "orkss_grot_01",
    "aelda_autarch_01",
    "tauta_crisis_01",
    "thous_sorcerer_01",
    "thous_infernal_01",
    "darka_hellblaster_01",
    "ultra_calgar_01",
    "guild_riptide_01",
    "guild_screamerkiller_01",
    "death_poxwalker_01",
]


def resolver(available: list[str] | None = None) -> SlugResolver:
    return SlugResolver(_AVATARS, _AVAILABLE if available is None else available)


def test_avatar_table_is_read_from_the_shipped_config_shape() -> None:
    config = {
        "clientGameConfig": {
            "avatars": [
                {"avatarId": "ultra_calgar_01", "condition": "hasUnit", "value": "ultraCalgar"},
                # Achievement unlocks name a quest, not a unit. Including them
                # would map a slug to "campaign_c3_complete".
                {"avatarId": "promo_01", "condition": "hasAchievement", "value": "c3done"},
            ]
        }
    }
    assert avatar_map(config) == {"ultraCalgar": "ultra_calgar_01"}


def test_faction_prefixes_are_derived_not_hardcoded() -> None:
    """The renaming factions are learned from the table itself."""
    prefixes = faction_prefixes(_AVATARS)
    assert prefixes["eldar"] == "aelda"
    assert prefixes["tau"] == "tauta"
    assert prefixes["orks"] == "orkss"
    assert prefixes["thous"] == "thous"


def test_a_plain_hero_resolves_authoritatively() -> None:
    result = resolver().resolve("ultraCalgar")
    assert result is not None
    assert (result.slug, result.source) == ("ultra_calgar_01", "avatar")


def test_scenario_prefix_is_stripped_back_to_the_real_hero() -> None:
    """`GuildBoss12Npc2DarkaHellblaster` is just a Hellblaster in a raid."""
    result = resolver().resolve("GuildBoss12Npc2DarkaHellblaster")
    assert result is not None
    assert (result.slug, result.source) == ("darka_hellblaster_01", "avatar-via-role-strip")


def test_raid_boss_uses_its_own_guild_art() -> None:
    result = resolver().resolve("GuildBoss11Boss1TauRiptide")
    assert result is not None
    assert (result.slug, result.source) == ("guild_riptide_01", "guild-boss")


def test_multi_word_boss_name_is_not_split_on_the_last_word() -> None:
    """A Screamer-Killer is one creature, not a Tyranid called "Killer"."""
    result = resolver().resolve("GuildBoss6Boss1TyranScreamerKiller")
    assert result is not None
    assert result.slug == "guild_screamerkiller_01"


def test_faction_token_covers_minions_absent_from_the_avatar_table() -> None:
    result = resolver().resolve("GuildBoss4Npc1OrksGrot")
    assert result is not None
    assert (result.slug, result.source) == ("orkss_grot_01", "faction-token")


def test_single_token_npc_is_found_by_scanning_known_prefixes() -> None:
    result = resolver().resolve("GuildBoss5Npc1Poxwalker")
    assert result is not None
    assert (result.slug, result.source) == ("death_poxwalker_01", "single-token-scan")


def test_ambiguous_single_token_refuses_to_guess() -> None:
    """Two factions with the same creature name is a coin flip, so: no answer.

    Rendering the wrong faction's model is a worse outcome than a placeholder,
    because it looks deliberate.
    """
    available = _AVAILABLE + ["orkss_poxwalker_01"]
    assert resolver(available).resolve("GuildBoss5Npc1Poxwalker") is None


def test_a_slug_with_no_bundle_is_never_returned() -> None:
    """The whole design rests on this: proposals are checked, not trusted."""
    assert resolver(available=[]).resolve("ultraCalgar") is None
    assert resolver(available=[]).resolve("GuildBoss11Boss1TauRiptide") is None


def test_unknown_identity_yields_nothing_rather_than_a_near_miss() -> None:
    assert resolver().resolve("GuildBoss7Npc3AstraVoxcaster") is None
    assert resolver().resolve("") is None
    assert resolver().resolve("somethingEntirelyNew") is None


# --- summons ----------------------------------------------------------------


_SUMMONS = {"tyranBiovore": "tyranSmnSporeMine", "votanMemnyr": "votanSmnSteeljack"}


def summoning_resolver() -> SlugResolver:
    available = _AVAILABLE + ["tyran_sporemine_01", "votan_steeljack_01", "tyran_biovore_01"]
    return SlugResolver(
        {**_AVATARS, "tyranBiovore": "tyran_biovore_01"}, available, summons=_SUMMONS
    )


def test_a_summon_resolves_to_its_own_art_not_its_summoners() -> None:
    """The replay names a summon after whoever made it, so binding on that
    identity puts 110 Biovores on a board that holds 110 spore mines."""
    result = summoning_resolver().resolve("tyranBiovore" + SUMMON_SUFFIX)
    assert result is not None
    assert (result.slug, result.source) == ("tyran_sporemine_01", "summon")
    # The summoner itself is unaffected.
    assert summoning_resolver().resolve("tyranBiovore").slug == "tyran_biovore_01"


def test_the_summon_infix_is_stripped_on_the_way_to_the_art() -> None:
    """Summon ids carry `Smn`; the art never does."""
    result = summoning_resolver().resolve("votanMemnyr" + SUMMON_SUFFIX)
    assert result is not None
    assert result.slug == "votan_steeljack_01"


def test_a_unit_that_summons_nothing_has_no_summon_art() -> None:
    assert summoning_resolver().resolve("ultraCalgar" + SUMMON_SUFFIX) is None


def test_a_summon_whose_art_is_missing_declines() -> None:
    resolver = SlugResolver(_AVATARS, _AVAILABLE, summons=_SUMMONS)
    assert resolver.resolve("tyranBiovore" + SUMMON_SUFFIX) is None


def test_the_summon_table_drops_ambiguous_summoners() -> None:
    """A Possessed can call a Bloodletter or a Blue Horror and the replay does
    not say which — a coin flip rendered as fact is worse than a placeholder."""
    config = {
        "clientGameConfig": {
            "units": {
                "summons": {"blackSmnBloodletter": {}, "thousSmnBlueHorror": {}, "aSmnB": {}},
                "abilities": {
                    "Possess": {"variables": ["blackSmnBloodletter", "thousSmnBlueHorror"]},
                    "Clear": {"variables": ["aSmnB"]},
                },
                "lineup": {
                    "blackPossession": {"activeAbilities": ["Possess"]},
                    "someHero": {"activeAbilities": ["Clear"]},
                },
            }
        }
    }
    mapping = summon_map(config)
    assert mapping == {"someHero": "aSmnB"}


def test_the_summon_table_is_derived_from_abilities_not_authored() -> None:
    """Both halves — hero→ability and ability→summon — are in the config, so
    the mapping cannot drift from the game."""
    config = {
        "clientGameConfig": {
            "units": {
                "summons": {"tyranSmnSporeMine": {}},
                "abilities": {"SporeBurst": {"variables": [{"v": "tyranSmnSporeMine"}]}},
                "lineup": {"tyranBiovore": {"passiveAbilities": ["SporeBurst"]}},
            }
        }
    }
    assert summon_map(config) == {"tyranBiovore": "tyranSmnSporeMine"}


def test_an_empty_config_yields_no_summons() -> None:
    assert summon_map({}) == {}


# --- plain ids reach the faction strategies ---------------------------------


def test_a_plain_id_can_reach_the_faction_token_strategy() -> None:
    """This used to be reachable only through the guild-raid prefix, so an
    ordinary id the avatar table does not list fell straight to a placeholder
    with its bundle sitting right there."""
    resolver = SlugResolver(_AVATARS, _AVAILABLE + ["tyran_sporemine_01"])
    result = resolver.resolve("tyranSporeMine")
    assert result is not None
    assert (result.slug, result.source) == ("tyran_sporemine_01", "faction-token")


def test_a_single_token_raid_npc_still_scans() -> None:
    """Regression: refactoring the faction split treated the lone token of
    `…Npc1Poxwalker` as a faction, leaving no name to search for."""
    result = resolver().resolve("GuildBoss5Npc1Poxwalker")
    assert result is not None
    assert (result.slug, result.source) == ("death_poxwalker_01", "single-token-scan")


def test_resolve_all_drops_the_unresolvable_without_failing() -> None:
    out = resolver().resolve_all(["ultraCalgar", "nope", "GuildBoss11Boss1TauRiptide"])
    assert sorted(out) == ["GuildBoss11Boss1TauRiptide", "ultraCalgar"]


# --- raid kinds resolve through the engine's own unit table -----------------


def test_raid_unit_map_drops_self_referential_kinds() -> None:
    payload = {
        "npcs": {
            "GuildBoss7Npc3AstraVoxcaster": {"unitId": "astraNpc3Voxcaster"},
            "GuildBossXNpc1Self": {"unitId": "GuildBossXNpc1Self"},
            "GuildBossXNpc2Empty": {},
        }
    }
    assert guild_raid_unit_map(payload) == {
        "GuildBoss7Npc3AstraVoxcaster": "astraNpc3Voxcaster"
    }


def test_raid_unit_map_reads_the_canonical_producer_field_name() -> None:
    """The engine's canonical ``build_guild_raid.py`` producer writes
    this field as ``templateUnitId``, not the older ``unitId`` — verified
    against BS main's ``docs/game-data/guild-raid/npcs.json``. Prefer it over
    ``unitId`` when both are present."""
    payload = {
        "npcs": {
            "GuildBoss10Npc1AdmecTechpriest": {
                "templateUnitId": "admecNpc2Techpriest",
                "sourceIdentity": {
                    "raidUnitId": "GuildBoss10Npc1AdmecTechpriest",
                    "visualId": "admecNpc2Techpriest",
                    "questUnitId": "admecNpc2Techpriest",
                },
            },
            "GuildBossXNpc1Self": {"templateUnitId": "GuildBossXNpc1Self"},
            "GuildBossYBoth": {
                "templateUnitId": "preferredId",
                "unitId": "legacyId",
            },
        }
    }
    assert guild_raid_unit_map(payload) == {
        "GuildBoss10Npc1AdmecTechpriest": "admecNpc2Techpriest",
        "GuildBossYBoth": "preferredId",
    }


def test_a_raid_kind_wears_the_art_the_game_names_for_it() -> None:
    """`GuildBoss3Npc5NecroSwarm` → `necroSmnSwarm`: the engine's raid data
    is the game's own indirection, checked before any name derivation."""
    r = SlugResolver(
        _AVATARS,
        _AVAILABLE + ["death_poxwalker_01"],
        raid_units={"GuildBoss5Npc2PoxwalkerSummon": "deathPoxwalker"},
    )
    result = r.resolve("GuildBoss5Npc2PoxwalkerSummon")
    assert result is not None
    assert (result.slug, result.source) == ("death_poxwalker_01", "raid-unit")


def test_the_raid_table_outranks_a_same_name_hero() -> None:
    """The raid's "Destroyer" is the Ophydian; the avatar table's
    `necroDestroyer` is the Hexmark — a different unit. The role-strip
    shortcut must not reach the hero when the raid table says otherwise."""
    avatars = {**_AVATARS, "necroDestroyer": "necro_hexmark_01"}
    available = _AVAILABLE + ["necro_hexmark_01", "necro_ophydian_01"]
    r = SlugResolver(
        avatars,
        available,
        raid_units={"GuildBoss3Npc4NecroDestroyer": "necroNpc4Destroyer"},
    )
    result = r.resolve("GuildBoss3Npc4NecroDestroyer")
    assert result is not None
    assert (result.slug, result.source) == ("necro_ophydian_01", "raid-unit")


def test_the_npc_infix_strips_back_to_a_real_hero() -> None:
    result = resolver().resolve("darkaNpc2Hellblaster")
    assert result is not None
    assert (result.slug, result.source) == ("darka_hellblaster_01", "avatar")


def test_nameless_npc_art_is_found_by_its_npc_number() -> None:
    """`astraNpc3Voxcaster` ships as `astra_npc_03` — the number is the name."""
    avatars = {**_AVATARS, "astraKell": "astra_kell_01"}
    r = SlugResolver(avatars, _AVAILABLE + ["astra_kell_01", "astra_npc_03"])
    result = r.resolve("astraNpc3Voxcaster")
    assert result is not None
    assert (result.slug, result.source) == ("astra_npc_03", "npc-index")
    # Without the bundle the number proves nothing, and the id declines.
    assert resolver().resolve("astraNpc3Voxcaster") is None


def test_a_hive_fleet_is_a_palette_not_a_creature() -> None:
    """All three fleet variants wear the base art — the `_02`/`_03` fleet
    bundles in the production cache are mesh-less stubs."""
    r = SlugResolver(_AVATARS, _AVAILABLE + ["tyran_termagant_01", "tyran_ripper_01"])
    for kind in (
        "GuildBoss1Npc1TyranTermagantLeviathan",
        "GuildBoss1Npc2TyranTermagantKronos",
        "GuildBoss1Npc3TyranTermagantGorgon",
    ):
        result = r.resolve(kind)
        assert result is not None, kind
        assert result.slug == "tyran_termagant_01"
    # The fleet token also comes off a compound name — RipperSwarm's art is
    # filed under its first word.
    result = r.resolve("GuildBoss2Npc2TyranRipperSwarmKronos")
    assert result is not None
    assert result.slug == "tyran_ripper_01"


def test_a_compound_name_can_be_filed_under_its_first_word() -> None:
    """`RubricMarine` ships as `thous_rubric_01`, not `thous_marine_01`."""
    r = SlugResolver(_AVATARS, _AVAILABLE + ["thous_rubric_01"])
    result = r.resolve("GuildBoss9Npc3ThousRubricMarine")
    assert result is not None
    assert (result.slug, result.source) == ("thous_rubric_01", "faction-token")


def test_a_pluralised_name_reaches_the_singular_art() -> None:
    """The Warboss summons `orksOrkBoys`; the art is `orkss_boy_01`."""
    r = SlugResolver(_AVATARS, _AVAILABLE + ["orkss_boy_01"])
    result = r.resolve("orksOrkBoys")
    assert result is not None
    assert (result.slug, result.source) == ("orkss_boy_01", "faction-token")


def test_a_named_faction_never_borrows_another_factions_model() -> None:
    """`NecroWarrior` with no `necro_warrior_01` must stay unbound rather
    than wear `tyran_warrior_01` — a wrong-faction model looks deliberate,
    which is worse than a placeholder."""
    avatars = {**_AVATARS, "necroReanimator": "necro_reanimator_01"}
    available = _AVAILABLE + ["necro_reanimator_01", "tyran_warrior_01"]
    assert SlugResolver(avatars, available).resolve("GuildBoss3Npc1NecroWarrior") is None
    # An id that never said its faction still scans (the Poxwalker path).
    result = SlugResolver(avatars, available).resolve("GuildBoss5Npc1Poxwalker")
    assert result is not None
    assert result.source == "single-token-scan"


def test_curated_aliases_are_existence_checked_like_everything_else() -> None:
    r = SlugResolver(_AVATARS, _AVAILABLE + ["tauta_drone_01", "tauta_drone_02"])
    sniper = r.resolve("tauSmnDroneSniper")
    shield = r.resolve("tauSmnDroneShield")
    assert sniper is not None and (sniper.slug, sniper.source) == ("tauta_drone_01", "curated")
    assert shield is not None and shield.slug == "tauta_drone_02"
    # No bundle on disk: the alias proposes, `available` still decides.
    assert resolver().resolve("tauSmnDroneSniper") is None


def test_a_raid_summon_kind_is_its_own_art_identity() -> None:
    """`GuildBoss…PoxwalkerSummon#summon` names the summon itself, not a
    summoner — the base identity is the right art."""
    r = SlugResolver(
        _AVATARS,
        _AVAILABLE + ["death_poxwalker_01"],
        raid_units={"GuildBoss5Npc2PoxwalkerSummon": "deathPoxwalker"},
    )
    result = r.resolve("GuildBoss5Npc2PoxwalkerSummon" + SUMMON_SUFFIX)
    assert result is not None
    assert (result.slug, result.source) == ("death_poxwalker_01", "summon-self")
    # A HERO id without a summon-table entry must still decline: falling back
    # to the summoner's own art is the 110-Biovores bug.
    hero = SlugResolver({**_AVATARS, "tyranBiovore": "tyran_biovore_01"},
                        _AVAILABLE + ["tyran_biovore_01"])
    assert hero.resolve("tyranBiovore" + SUMMON_SUFFIX) is None
