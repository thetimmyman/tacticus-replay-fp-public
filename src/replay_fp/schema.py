"""Engine-agnostic playback schema.

This is the contract between the reduction (Python, headless, tested) and any
renderer (Godot today, possibly Unreal later). Nothing here imports an engine,
a graphics library, or the battle simulator — that is the whole point. Swapping
renderers must cost you the renderer only, never the timeline.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class Hex:
    """Board coordinate in even-q offset space (q=column, r=row)."""

    q: int
    r: int

    @classmethod
    def from_payload(cls, raw: Any) -> "Hex | None":
        if not isinstance(raw, dict):
            return None
        q, r = raw.get("q"), raw.get("r")
        if q is None or r is None:
            return None
        qi, ri = int(q), int(r)
        cached = _HEX_POOL.get((qi, ri))
        return cached if cached is not None else cls(q=qi, r=ri)


_HEX_POOL: dict[tuple[int, int], Hex] = {
    (q, r): Hex(q=q, r=r) for q in range(32) for r in range(32)
}


@dataclass(slots=True)
class UnitSpec:
    """A combatant's static identity and starting placement."""

    unit_id: str
    static_unit_id: str | None = None
    display_name: str | None = None
    team: str | None = None
    unit_type: str | None = None
    is_boss: bool = False
    initial_hp: int = 0
    max_hp: int = 0
    attack: int | None = None
    #: What the decoder narrowed an anonymous NPC down to, when it could not
    #: name one. Kept for timeline compatibility; the engine
    #: converter names boss-side NPCs positionally, so this is rarely populated.
    candidate_ids: list[str] = field(default_factory=list)
    spawn: Hex | None = None
    #: Multi-tile bosses occupy several hexes. Length > 1 is why this is 3D.
    footprint: list[Hex] = field(default_factory=list)
    footprint_orientation: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "static_unit_id": self.static_unit_id,
            "display_name": self.display_name,
            "team": self.team,
            "unit_type": self.unit_type,
            "is_boss": self.is_boss,
            "initial_hp": self.initial_hp,
            "max_hp": self.max_hp,
            "attack": self.attack,
            "candidate_ids": list(self.candidate_ids),
            "spawn": None if self.spawn is None else {"q": self.spawn.q, "r": self.spawn.r},
            "footprint": [{"q": h.q, "r": h.r} for h in self.footprint],
            "footprint_orientation": self.footprint_orientation,
        }


@dataclass(slots=True)
class Scene:
    """Everything static: the board, and who starts where."""

    board_id: str | None = None
    board_width: int = 0
    board_height: int = 0
    scenario_id: str | None = None
    seed: Any = None
    boss_tier: Any = None
    boss_hp: Any = None
    player_spawn_positions: Any = None
    boss_spawn_positions: Any = None
    units: list[UnitSpec] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "board_id": self.board_id,
            "board_width": self.board_width,
            "board_height": self.board_height,
            "scenario_id": self.scenario_id,
            "seed": self.seed,
            "boss_tier": self.boss_tier,
            "boss_hp": self.boss_hp,
            "player_spawn_positions": self.player_spawn_positions,
            "boss_spawn_positions": self.boss_spawn_positions,
            "units": [u.to_dict() for u in self.units],
        }


def _plain_data_value(value: Any) -> Any:
    if isinstance(value, Hex):
        return {"q": value.q, "r": value.r}
    if isinstance(value, list):
        return [_plain_data_value(item) for item in value]
    if isinstance(value, tuple):
        return [_plain_data_value(item) for item in value]
    if isinstance(value, dict):
        return {k: _plain_data_value(v) for k, v in value.items()}
    return value


@dataclass(slots=True)
class Keyframe:
    """One thing that happened, at a point on the turn axis.

    ``kind`` is the renderer's dispatch key. ``data`` carries whatever that
    kind needs and nothing else.
    """

    seq: int
    turn: int
    kind: str
    phase: str | None = None
    actor: str | None = None
    target: str | None = None
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "turn": self.turn,
            "kind": self.kind,
            "phase": self.phase,
            "actor": self.actor,
            "target": self.target,
            "data": {k: _plain_data_value(v) for k, v in self.data.items()},
        }


#: Keys inside ``Keyframe.data`` that hold a board coordinate. Revived on load
#: so a timeline read from disk is indistinguishable from one just built.
_HEX_DATA_KEYS = ("to", "at", "from")


@dataclass(slots=True)
class Timeline:
    """A replay, reduced to a renderable timeline."""

    schema_version: int = SCHEMA_VERSION
    source_replay: str | None = None
    scene: Scene = field(default_factory=Scene)
    keyframes: list[Keyframe] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "source_replay": self.source_replay,
            "scene": self.scene.to_dict(),
            "keyframes": [kf.to_dict() for kf in self.keyframes],
            "stats": dict(self.stats),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Timeline":
        """Inverse of :meth:`to_dict` — the renderer's entry point."""
        raw_scene = payload.get("scene") or {}
        scene = Scene(
            **{
                key: raw_scene.get(key)
                for key in (
                    "board_id",
                    "scenario_id",
                    "seed",
                    "boss_tier",
                    "boss_hp",
                    "player_spawn_positions",
                    "boss_spawn_positions",
                )
            },
            board_width=int(raw_scene.get("board_width") or 0),
            board_height=int(raw_scene.get("board_height") or 0),
            units=[
                UnitSpec(
                    **{
                        **{k: v for k, v in raw_unit.items() if k not in ("spawn", "footprint")},
                        "spawn": Hex.from_payload(raw_unit.get("spawn")),
                        "footprint": [
                            h
                            for h in (
                                Hex.from_payload(t) for t in (raw_unit.get("footprint") or [])
                            )
                            if h is not None
                        ],
                    }
                )
                for raw_unit in (raw_scene.get("units") or [])
            ],
        )

        keyframes = []
        for raw in payload.get("keyframes") or []:
            data = dict(raw.get("data") or {})
            for key in _HEX_DATA_KEYS:
                if key in data:
                    revived = Hex.from_payload(data[key])
                    if revived is not None:
                        data[key] = revived
            keyframes.append(
                Keyframe(
                    seq=int(raw.get("seq", 0) or 0),
                    turn=int(raw.get("turn", 0) or 0),
                    kind=raw["kind"],
                    phase=raw.get("phase"),
                    actor=raw.get("actor"),
                    target=raw.get("target"),
                    data=data,
                )
            )

        return cls(
            schema_version=int(payload.get("schema_version", SCHEMA_VERSION)),
            source_replay=payload.get("source_replay"),
            scene=scene,
            keyframes=keyframes,
            stats=dict(payload.get("stats") or {}),
        )

    @property
    def turns(self) -> int:
        return max((kf.turn for kf in self.keyframes), default=0)

    def of_kind(self, kind: str) -> list[Keyframe]:
        return [kf for kf in self.keyframes if kf.kind == kind]
