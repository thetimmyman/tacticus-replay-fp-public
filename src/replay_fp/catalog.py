"""The adventure hall: encounters, ranked replays, and team leaderboards.

Everything here is derived from the timelines themselves — no analytics
database, no leaderboard API, no network. A corpus is self-describing: who
fought, on which board, against which boss, and how much damage they did are
all in the reduction already. That keeps the hall runnable from a clean
checkout and keeps its numbers internally consistent.

Two derivations are load-bearing and easy to get wrong:

* **Team composition is heroes and Machines of War only.** Summons carry their
  summoner's name, so "every player unit" counts one Marshall six times and
  produces a team hash that changes with how many summons happened to spawn.
* **Damage is attributed by the *actor's* team**, not by the event. A replay's
  damage events include the boss hitting you.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Sequence

from .assets import art_key
from .schema import Timeline

#: Unit types that constitute a player's declared team.
TEAM_UNIT_TYPES = frozenset({"hero", "mow"})

#: `GuildBoss9Boss1ThousMagnus` and `GuildBoss9MiniBoss2ThousInfernalMaster`
#: are the same raid boss's content. The prefix is the family.
_FAMILY_RE = re.compile(r"^(GuildBoss\d+)")


def boss_family(boss_art: str | None) -> str | None:
    """Group a boss/mini-boss id to its raid family, e.g. ``GuildBoss9``."""
    if not boss_art:
        return None
    found = _FAMILY_RE.match(boss_art)
    return found.group(1) if found else None


def team_hash(team: Sequence[str]) -> str:
    """Stable short hash of a composition, order-independent."""
    joined = "|".join(sorted(team))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:12]


@dataclass
class ReplayMetrics:
    """One attempt, scored."""

    stem: str
    board_id: str | None = None
    boss_art: str | None = None
    family: str | None = None
    turns: int = 0
    duration: float = 0.0
    damage_dealt: int = 0
    damage_taken: int = 0
    team: list[str] = field(default_factory=list)
    team_hash: str = ""
    player_losses: int = 0
    enemies_killed: int = 0
    boss_hp_remaining: int | None = None
    boss_max_hp: int | None = None

    @property
    def damage_per_turn(self) -> float:
        return self.damage_dealt / self.turns if self.turns else 0.0

    @property
    def cleared(self) -> bool:
        """True when the boss finished at zero HP."""
        return self.boss_hp_remaining == 0

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["damage_per_turn"] = round(self.damage_per_turn, 1)
        payload["cleared"] = self.cleared
        return payload


@dataclass
class Encounter:
    """One board you can select in the hall."""

    board_id: str
    boss_art: str | None = None
    family: str | None = None
    replays: list[ReplayMetrics] = field(default_factory=list)

    @property
    def attempts(self) -> int:
        return len(self.replays)

    @property
    def best(self) -> ReplayMetrics | None:
        return self.replays[0] if self.replays else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "board_id": self.board_id,
            "boss_art": self.boss_art,
            "family": self.family,
            "attempts": self.attempts,
            "best_damage": self.best.damage_dealt if self.best else 0,
            "replays": [r.to_dict() for r in self.replays],
        }


@dataclass
class TeamStanding:
    """A composition, aggregated across every attempt that used it."""

    team_hash: str
    team: list[str]
    attempts: int = 0
    best_damage: int = 0
    total_damage: int = 0
    boards: list[str] = field(default_factory=list)
    best_replay: str | None = None

    @property
    def average_damage(self) -> float:
        return self.total_damage / self.attempts if self.attempts else 0.0

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["average_damage"] = round(self.average_damage, 1)
        return payload


def measure(timeline: Timeline, *, duration: float = 0.0) -> ReplayMetrics:
    """Score one timeline. Pure."""
    scene = timeline.scene
    team_of = {u.unit_id: u.team for u in scene.units}
    type_of = {u.unit_id: u.unit_type for u in scene.units}

    boss = next(
        (u for u in scene.units if u.is_boss or u.unit_type == "boss"),
        None,
    )
    team = sorted(
        {
            art_key(u)
            for u in scene.units
            if u.team == "player" and (u.unit_type or "") in TEAM_UNIT_TYPES
        }
    )

    dealt = taken = 0
    boss_hp: int | None = None
    for keyframe in timeline.of_kind("damage"):
        amount = int(keyframe.data.get("final_damage") or keyframe.data.get("damage") or 0)
        actor_team = team_of.get(keyframe.actor or "")
        if actor_team == "player":
            dealt += amount
        elif actor_team == "boss":
            taken += amount
        if boss is not None and keyframe.target == boss.unit_id:
            remaining = keyframe.data.get("remaining_hp")
            if remaining is not None:
                boss_hp = int(remaining)

    losses = kills = 0
    for keyframe in timeline.of_kind("death"):
        victim = keyframe.data.get("victim") or keyframe.target or ""
        if team_of.get(victim) == "player" and (type_of.get(victim) or "") in TEAM_UNIT_TYPES:
            losses += 1
        elif team_of.get(victim) == "boss":
            kills += 1

    return ReplayMetrics(
        stem=(timeline.source_replay or "").removesuffix(".txt"),
        board_id=scene.board_id,
        boss_art=art_key(boss) if boss is not None else None,
        family=boss_family(art_key(boss)) if boss is not None else None,
        turns=timeline.turns,
        duration=round(duration, 2),
        damage_dealt=dealt,
        damage_taken=taken,
        team=team,
        team_hash=team_hash(team),
        player_losses=losses,
        enemies_killed=kills,
        boss_hp_remaining=boss_hp,
        boss_max_hp=boss.max_hp if boss is not None else None,
    )


class Catalog:
    """The hall's data model: browse encounters, rank replays and teams."""

    def __init__(self, metrics: Iterable[ReplayMetrics] = ()) -> None:
        self.metrics: list[ReplayMetrics] = list(metrics)

    @classmethod
    def from_timelines(cls, timelines: Iterable[Timeline]) -> "Catalog":
        return cls(measure(t) for t in timelines)

    def encounters(self) -> list[Encounter]:
        """Encounters, richest first; replays within each ranked by damage."""
        grouped: dict[str, Encounter] = {}
        for metric in self.metrics:
            board = metric.board_id or "unknown"
            encounter = grouped.setdefault(
                board,
                Encounter(board_id=board, boss_art=metric.boss_art, family=metric.family),
            )
            encounter.replays.append(metric)
        for encounter in grouped.values():
            encounter.replays.sort(key=lambda m: (-m.damage_dealt, m.stem))
        return sorted(
            grouped.values(),
            key=lambda e: (-(e.best.damage_dealt if e.best else 0), e.board_id),
        )

    def families(self) -> dict[str, list[Encounter]]:
        """Encounters grouped by raid boss family, for a two-level hall."""
        grouped: dict[str, list[Encounter]] = {}
        for encounter in self.encounters():
            grouped.setdefault(encounter.family or "unknown", []).append(encounter)
        return grouped

    def top_replays(self, limit: int = 10, *, board_id: str | None = None) -> list[ReplayMetrics]:
        pool = [m for m in self.metrics if board_id is None or m.board_id == board_id]
        return sorted(pool, key=lambda m: (-m.damage_dealt, m.stem))[:limit]

    def top_teams(self, limit: int = 10) -> list[TeamStanding]:
        """Compositions ranked by their best single attempt."""
        standings: dict[str, TeamStanding] = {}
        for metric in self.metrics:
            if not metric.team:
                continue
            standing = standings.setdefault(
                metric.team_hash,
                TeamStanding(team_hash=metric.team_hash, team=list(metric.team)),
            )
            standing.attempts += 1
            standing.total_damage += metric.damage_dealt
            if metric.damage_dealt > standing.best_damage:
                standing.best_damage = metric.damage_dealt
                standing.best_replay = metric.stem
            if metric.board_id and metric.board_id not in standing.boards:
                standing.boards.append(metric.board_id)
        for standing in standings.values():
            standing.boards.sort()
        return sorted(
            standings.values(), key=lambda s: (-s.best_damage, s.team_hash)
        )[:limit]

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "encounters": [e.to_dict() for e in self.encounters()],
            "families": {
                family: [e.board_id for e in encounters]
                for family, encounters in sorted(self.families().items())
            },
            "top_teams": [t.to_dict() for t in self.top_teams(limit=25)],
        }
