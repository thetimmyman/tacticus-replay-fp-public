"""Resolve a replay's unit identity to the game's art-asset slug.

A replay names combatants in game-logic terms — ``orksWarboss``,
``GuildBoss11Boss1TauRiptide``. The art ships under a different vocabulary —
``orkss_warboss_01``, ``guild_riptide_01``. Nothing in the replay, and nothing
in the shipped unit definitions, states the link: the client derives it in
compiled code. So this module has to reconstruct it.

The reconstruction is only trustworthy because of one rule, applied without
exception: **a resolution is only returned if the slug names a bundle that
actually exists.** Every strategy below proposes candidates; ``available``
decides. A rule that would invent ``astra_voxcaster_01`` yields nothing rather
than a binding that fails at load time, and the unit lands in the honest
backlog instead.

Strategies, most authoritative first — :class:`Resolution` records which one
fired so the mapping stays auditable rather than a black box:

``avatar``
    The shipped game config's avatar-unlock table pairs an ``avatarId`` (a
    slug) with the ``hasUnit`` condition (a unit id). That is the game telling
    us the mapping directly, for every playable hero.
``avatar-via-role-strip``
    Guild-raid combatants wear a scenario prefix: ``GuildBoss12Npc2Darka``
    ``Hellblaster`` is the ordinary ``darkaHellblaster``. Strip the prefix and
    the authoritative table answers.
``guild-boss``
    Raid bosses have their own art, filed as ``guild_<name>_01``.
``faction-token``
    The remaining minions follow ``<faction>_<name>_01``. The faction prefix
    map is *derived from the avatar table* (``eldar``→``aelda``, ``tau``→
    ``tauta``, ``orks``→``orkss``) rather than hardcoded, so it cannot drift
    from the game's own naming.
``single-token-scan``
    A few NPCs carry no faction token at all (``…Npc1Poxwalker``). Scanning
    the known prefixes is only safe because an unambiguous hit is required:
    two matching prefixes means no answer — and the scan is skipped entirely
    when the id *names* its faction, because a cross-faction hit there is a
    wrong-faction stand-in (``NecroWarrior`` must not wear ``tyran_warrior``).
``raid-unit``
    The engine's guild-raid data pairs every ``GuildBoss…`` kind with the
    ordinary unit id whose art it wears (``GuildBoss7Npc3AstraVoxcaster`` →
    ``astraNpc3Voxcaster``). Extracted from the shipped LOKI config, so this
    is the game telling us directly — it is what lets raid NPCs that never
    appeared in a capture still bind ahead of time.
``npc-index``
    Nameless NPC art is filed by its npc number: ``astraNpc3Voxcaster`` ships
    as ``astra_npc_03``. Only proposed when the id carries that number.
``curated``
    Three ids whose art naming is not derivable (see ``CURATED_ALIASES``).
    Each entry records the evidence that picked it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

#: Scenario prefix on guild-raid combatants: ``GuildBoss<n><Role><n><Name>``.
_ROLE_PREFIX = re.compile(r"^GuildBoss\d+(Boss|MiniBoss|Minion|Npc|LootObj)\d*(.*)$")

#: Split a PascalCase remainder into words. ``TyranScreamerKiller`` -> 3 tokens.
_PASCAL_TOKEN = re.compile(r"[A-Z][a-z0-9]*")

#: The leading lowercase run of a unit id — ``orksWarboss`` -> ``orks``.
_ID_FACTION = re.compile(r"^([a-z]+)")

#: Marks an art identity as "whatever this unit summons", not the unit itself.
#: A summon is its own creature; see :meth:`SlugResolver._resolve_summon`.
SUMMON_SUFFIX = "#summon"

#: Summon ids carry an ``Smn`` infix the art never does: ``tyranSmnSporeMine``
#: against ``tyran_sporemine_01``. Removed once, on the way to resolution.
_SUMMON_INFIX = re.compile(r"^([a-z]+)Smn")

#: Ordinary NPC ids carry a numbered infix — ``astraNpc3Voxcaster``. The art
#: usually drops it (``darkaNpc2Hellblaster`` → ``darka_hellblaster_01``), but
#: nameless NPC art keeps the *number*: ``astra_npc_03``.
_NPC_INFIX = re.compile(r"^([a-z]+)Npc(\d+)")

#: Tyranid raid kinds ship in three hive-fleet palettes. The fleet is a skin,
#: not a creature: the ``_02``/``_03`` fleet bundles in the production cache
#: are mesh-less stubs, so every fleet wears the base ``_01`` art. The digit
#: order itself is the game's (`Effect1Leviathan/Effect2Kronos/Effect3Gorgon`
#: in the client metadata), kept here only as documentation.
_FLEET_TOKENS = frozenset({"Leviathan", "Kronos", "Gorgon"})

#: Ids whose art naming is genuinely not derivable, each pinned by evidence
#: rather than guessed — and still existence-checked like every proposal:
#:
#: ``tauSmnDroneSniper`` → ``tauta_drone_01``
#:     The MV71 Sniper Drone. Of the four numbered drone bundles this is the
#:     only one whose mesh is elongated along the facing axis (2.79 m against
#:     a 1.13 m body — the sniper rifle); the others are a compact disc, a
#:     0.3 m mini-drone and a 3 m Farsight-orange mast.
#: ``tauSmnDroneShield`` → ``tauta_drone_02``
#:     The MV52 Shield Drone: the compact plain disc, and the only drone
#:     bundle shipping the full NPC clip set (idle/move/attack/hit/death).
#: ``necroNpc4Destroyer`` → ``necro_ophydian_01``
#:     The raid data names this kind "Ophydian Destroyer". The avatar table's
#:     ``necroDestroyer`` is the *Hexmark* Destroyer — a different unit —
#:     so the NpcN-strip path must not be allowed to reach it.
CURATED_ALIASES = {
    "tauSmnDroneSniper": "tauta_drone_01",
    "tauSmnDroneShield": "tauta_drone_02",
    "necroNpc4Destroyer": "necro_ophydian_01",
}


def _strip_summon_infix(summon_id: str) -> str:
    return _SUMMON_INFIX.sub(r"\1", summon_id, count=1)


def guild_raid_unit_map(payload: Mapping) -> dict[str, str]:
    """Raid kind -> the ordinary unit id whose art it wears.

    Read from the engine's guild-raid extraction (``npcs.json``). The
    canonical producer (BS ``scripts/canonical/build_guild_raid.py``) names
    this field ``templateUnitId`` — derived from the shipped LOKI config's
    own ``visualId``/``questUnitId``, falling back to the raid unit's own id
    when neither is present. Older snapshots wrote the same value under the
    key ``unitId``; both are accepted, ``templateUnitId`` first. Kinds that
    point at themselves carry no information and are dropped.
    """
    npcs = payload.get("npcs") or {}
    out: dict[str, str] = {}
    for kind, entry in npcs.items():
        entry = entry or {}
        unit = str(entry.get("templateUnitId") or entry.get("unitId") or "")
        if unit and unit != kind:
            out[str(kind)] = unit
    return out


def summon_map(config: Mapping) -> dict[str, str]:
    """Summoner unit id -> the id of what it summons.

    Derived, not authored: a hero's abilities name the summon they create, and
    the ability definitions name it back. Both halves are in the shipped
    config, so this cannot drift from the game.

    **Ambiguous summoners are dropped.** A Possessed can call a Bloodletter or
    a Blue Horror and the replay does not say which, so it keeps a placeholder
    rather than being given a coin flip that renders as fact — the same rule
    the rest of this module follows.
    """
    client = config.get("clientGameConfig", config)
    units = client.get("units") or {}
    summons = set(units.get("summons") or {})
    abilities = units.get("abilities") or {}
    lineup = units.get("lineup") or {}
    if not summons or not abilities:
        return {}

    by_ability: dict[str, set[str]] = {}
    for ability_id, ability in abilities.items():
        blob = json.dumps(ability)
        named = {s for s in summons if f'"{s}"' in blob}
        if named:
            by_ability[str(ability_id)] = named

    out: dict[str, str] = {}
    for hero, entry in lineup.items():
        named: set[str] = set()
        for group in ("activeAbilities", "passiveAbilities"):
            for ability in entry.get(group) or []:
                key = ability if isinstance(ability, str) else str(
                    (ability or {}).get("id") or (ability or {}).get("abilityId") or ""
                )
                named |= by_ability.get(str(key), set())
        if len(named) == 1:
            out[str(hero)] = next(iter(named))
    return out


@dataclass(frozen=True)
class Resolution:
    """One unit identity bound to one asset slug, and how we got there."""

    key: str
    slug: str
    source: str


def avatar_map(config: Mapping) -> dict[str, str]:
    """Unit id -> asset slug, from the shipped game config's avatar table.

    Entries are ``{"avatarId": "ultra_tigurius_01", "condition": "hasUnit",
    "value": "ultraTigurius"}``. Only ``hasUnit`` rows carry a unit id; the
    others unlock on achievements and would map a slug to a quest name.

    First writer wins, so the table stays stable if the game ever ships two
    avatars for one hero.
    """
    client = config.get("clientGameConfig", config)
    out: dict[str, str] = {}
    for entry in client.get("avatars") or []:
        if entry.get("condition") != "hasUnit":
            continue
        unit, slug = entry.get("value"), entry.get("avatarId")
        if unit and slug:
            out.setdefault(str(unit), str(slug))
    return out


def faction_prefixes(avatars: Mapping[str, str]) -> dict[str, str]:
    """Derive ``id prefix -> slug prefix`` from the authoritative table.

    ``eldarAutarch``/``aelda_autarch_01`` teaches ``eldar``→``aelda`` without
    anyone writing that down. Most common wins, so a single odd hero cannot
    redefine a faction.
    """
    tally: dict[tuple[str, str], int] = {}
    for unit, slug in avatars.items():
        match = _ID_FACTION.match(unit)
        if not match:
            continue
        pair = (match.group(1), slug.split("_", 1)[0])
        tally[pair] = tally.get(pair, 0) + 1

    best: dict[str, tuple[int, str]] = {}
    for (unit_prefix, slug_prefix), count in tally.items():
        current = best.get(unit_prefix)
        # Tie-break on the slug alphabetically so the map is deterministic.
        if current is None or (count, slug_prefix) > (current[0], current[1]):
            best[unit_prefix] = (count, slug_prefix)
    return {unit: slug for unit, (_, slug) in best.items()}


def _lower_first(text: str) -> str:
    return text[:1].lower() + text[1:]


def _name_candidates(names: list[str]) -> list[str]:
    """Orderings a multi-word name might be filed under, most faithful first.

    The whole name (``StealthSuit`` → ``stealthsuit``), then the last word
    (``GrotTank`` → ``tank``), then the first (``RubricMarine`` →
    ``rubric``), then the last word depluralised (``OrkBoys`` → ``boy`` —
    the shipped data pluralises where the art does not). Order matters:
    every candidate is existence-checked, so a more faithful spelling that
    exists always beats a looser one.
    """
    out = ["".join(names).lower(), names[-1].lower()]
    if len(names) > 1:
        out.append(names[0].lower())
    last = names[-1].lower()
    if last.endswith("s") and len(last) > 3:
        out.append(last[:-1])
    seen: set[str] = set()
    return [n for n in out if n and not (n in seen or seen.add(n))]


class SlugResolver:
    """Maps unit identities to asset slugs that are known to exist."""

    def __init__(
        self,
        avatars: Mapping[str, str],
        available: Iterable[str],
        prefixes: Mapping[str, str] | None = None,
        summons: Mapping[str, str] | None = None,
        raid_units: Mapping[str, str] | None = None,
    ) -> None:
        self._avatars = dict(avatars)
        self._available = frozenset(available)
        self._prefixes = dict(prefixes if prefixes is not None else faction_prefixes(avatars))
        self._summons = dict(summons or {})
        self._raid_units = dict(raid_units or {})

    @property
    def available(self) -> frozenset[str]:
        return self._available

    @property
    def prefixes(self) -> dict[str, str]:
        return dict(self._prefixes)

    def _exists(self, slug: str | None) -> str | None:
        return slug if slug and slug in self._available else None

    def resolve(self, key: str) -> Resolution | None:
        """Return the slug for one unit identity, or ``None`` to leave it unbound."""
        if not key:
            return None

        if key.endswith(SUMMON_SUFFIX):
            return self._resolve_summon(key)

        slug = self._exists(CURATED_ALIASES.get(key))
        if slug:
            return Resolution(key, slug, "curated")

        slug = self._exists(self._avatars.get(key))
        if slug:
            return Resolution(key, slug, "avatar")

        # The engine's raid data states which unit's art this kind wears —
        # checked before any name derivation because it is the game's own
        # answer (it is what distinguishes the raid's "Destroyer" from the
        # hero of the same name).
        raid_unit = self._raid_units.get(key)
        if raid_unit and raid_unit != key:
            inner = self.resolve(raid_unit)
            if inner is not None:
                return Resolution(key, inner.slug, "raid-unit")

        match = _ROLE_PREFIX.match(key)
        if match:
            role, remainder = match.group(1), match.group(2)
            # The scenario prefix is decoration; underneath is often a real hero.
            slug = self._exists(self._avatars.get(_lower_first(remainder)))
            if slug:
                return Resolution(key, slug, "avatar-via-role-strip")
            tokens = _PASCAL_TOKEN.findall(remainder)
            if len(tokens) >= 2 and tokens[-1] in _FLEET_TOKENS:
                # A hive fleet is a palette, not a creature; see _FLEET_TOKENS.
                tokens = tokens[:-1]
            if not tokens:
                return None
            if role == "Boss":
                # `TyranScreamerKiller` is one creature, not a Tyranid named
                # Killer, so the whole name after the faction is tried before
                # the last word.
                for name in ("".join(tokens[1:]).lower(), tokens[-1].lower()):
                    slug = self._exists(f"guild_{name}_01") if name else None
                    if slug:
                        return Resolution(key, slug, "guild-boss")
            # With a single token there is no faction to strip — `…Npc1
            # Poxwalker` is a name on its own, and treating it as a faction
            # leaves nothing to search for.
            if len(tokens) >= 2:
                faction = self._prefixes.get(tokens[0].lower(), tokens[0].lower())
                names = tokens[1:]
                named_faction = tokens[0].lower() in self._prefixes
            else:
                faction, names, named_faction = None, tokens, False
        else:
            infixed = self._resolve_infixed(key)
            if infixed is not None:
                return infixed
            # A plain camelCase id: leading lowercase run is the faction, the
            # PascalCase remainder is the name. This used to be reachable only
            # through the guild-raid prefix, which meant an ordinary id the
            # avatar table does not list — every summon — fell straight through
            # to a placeholder even though its bundle was sitting right there.
            leading = _ID_FACTION.match(key)
            if not leading:
                return None
            faction = self._prefixes.get(leading.group(1), leading.group(1))
            names = _PASCAL_TOKEN.findall(key[leading.end() :])
            named_faction = leading.group(1) in self._prefixes

        if faction and names:
            for name in _name_candidates(names):
                slug = self._exists(f"{faction}_{name}_01")
                if slug:
                    return Resolution(key, slug, "faction-token")

        # The cross-faction scan is only for ids that never said their
        # faction. `NecroWarrior` failing to find `necro_warrior_01` must
        # stay unbound rather than borrow `tyran_warrior_01` — a wrong-faction
        # model looks deliberate, which is worse than a placeholder.
        if len(names) == 1 and not named_faction:
            name = names[0].lower()
            hits = sorted(
                {
                    candidate
                    for prefix in set(self._prefixes.values())
                    if (candidate := f"{prefix}_{name}_01") in self._available
                }
            )
            # Two factions with the same creature name is a coin flip, and a
            # coin flip that renders the wrong model is worse than a placeholder.
            if len(hits) == 1:
                return Resolution(key, hits[0], "single-token-scan")

        return None

    def _resolve_infixed(self, key: str) -> Resolution | None:
        """Ordinary ids with an ``Npc<n>``/``Smn`` infix the art never keeps.

        ``darkaNpc2Hellblaster`` is the hero ``darkaHellblaster`` doing NPC
        duty, so the stripped id is tried first. Nameless NPC art instead
        keeps the *number* — ``astraNpc3Voxcaster`` ships as ``astra_npc_03``
        — so that candidate follows, and only when the id carries the number.
        """
        npc = _NPC_INFIX.match(key)
        if npc:
            stripped = self.resolve(npc.group(1) + key[npc.end() :])
            if stripped is not None:
                return Resolution(key, stripped.slug, stripped.source)
            prefix = self._prefixes.get(npc.group(1), npc.group(1))
            slug = self._exists(f"{prefix}_npc_{int(npc.group(2)):02d}")
            if slug:
                return Resolution(key, slug, "npc-index")
            return None
        stripped_id = _strip_summon_infix(key)
        if stripped_id != key:
            inner = self.resolve(stripped_id)
            if inner is not None:
                return Resolution(key, inner.slug, inner.source)
        return None

    def _resolve_summon(self, key: str) -> Resolution | None:
        """A summon is its own creature, not a small copy of its summoner.

        The replay names a summon after whoever made it — ``tyranBiovore:
        spawned_150`` — so binding on that identity renders 110 Biovores where
        the board holds 110 spore mines. The shipped config knows better: a
        hero's abilities name the summon they create, and that summon has its
        own art.
        """
        summoner = key[: -len(SUMMON_SUFFIX)]
        summon = self._summons.get(summoner)
        if not summon:
            # Guild-raid ids name the summon ITSELF (`…Npc2PoxwalkerSummon`),
            # not its creator, so the base identity is the right art. Hero ids
            # must never take this path — falling back to the summoner's own
            # art is exactly the 110-Biovores bug the summon table exists to
            # prevent.
            if _ROLE_PREFIX.match(summoner):
                resolved = self.resolve(summoner)
                if resolved is not None:
                    return Resolution(key, resolved.slug, "summon-self")
            return None
        # `resolve` strips the `Smn` infix itself (see `_resolve_infixed`),
        # and checks the curated aliases first — both matter for summon ids.
        resolved = self.resolve(summon)
        if resolved is None:
            return None
        return Resolution(key, resolved.slug, "summon")

    def resolve_all(self, keys: Iterable[str]) -> dict[str, Resolution]:
        out: dict[str, Resolution] = {}
        for key in keys:
            resolution = self.resolve(key)
            if resolution is not None:
                out[key] = resolution
        return out


def load_config(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_resolver(
    config_path: str | Path,
    bundle_root: str | Path,
    raid_npcs_path: str | Path | None = None,
) -> SlugResolver:
    """Build a resolver from the shipped config and the on-disk bundle set.

    ``raid_npcs_path`` is the engine's guild-raid ``npcs.json`` extraction;
    optional because playback (and the test suite) must run without an engine
    checkout — without it, raid kinds simply lean on the name derivations.
    """
    root = Path(bundle_root)
    available = sorted(p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    config = load_config(config_path)
    raid_units: dict[str, str] = {}
    if raid_npcs_path is not None and Path(raid_npcs_path).is_file():
        raid_units = guild_raid_unit_map(load_config(raid_npcs_path))
    return SlugResolver(
        avatar_map(config), available, summons=summon_map(config), raid_units=raid_units
    )
