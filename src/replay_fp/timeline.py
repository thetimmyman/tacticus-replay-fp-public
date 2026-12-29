"""Reduce an OracleTrace event stream to a playback :class:`Timeline`.

Split deliberately in two:

* :func:`reduce_events` — pure. Events in, timeline out. No engine, no I/O.
  This is where every test lives and where an agent can work safely.
* :func:`build_timeline` — the thin impure shell that asks the engine to decode
  a ``.replay.txt`` and hands the result to the pure half.

Traps encoded here, learned the expensive way upstream:

* ``unit_died`` carries **source = killer, target = victim**. We rename them on
  the way out so no renderer ever has to remember that.
* Move destinations live on ``payload.position`` as even-q ``{q, r}``, on
  ``action_executed`` events with ``action_type == "move"``.
* Ability targets arrive **already resolved** to unit ids — do not re-resolve.
"""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from .schema import Hex, Keyframe, Scene, Timeline, UnitSpec

#: Trace event types we turn into keyframes, mapped to renderer dispatch kinds.
_LIFECYCLE_KINDS = {
    "turn_start": "turn_start",
    "unit_spawned": "spawn",
    "unit_died": "death",
    "damage_applied": "damage",
    "effect_applied": "effect_applied",
    "effect_expired": "effect_expired",
}

_SCENE_KEYS = (
    "board_id",
    "board_width",
    "board_height",
    "scenario_id",
    "seed",
    "boss_tier",
    "boss_hp",
    "player_spawn_positions",
    "boss_spawn_positions",
)


def _get(obj: Any, name: str, default: Any = None) -> Any:
    """Read an attribute or a mapping key — engine UnitInfo is a dataclass."""
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _hexes(raw: Any) -> list[Hex]:
    if not isinstance(raw, (list, tuple)):
        return []
    out = [Hex.from_payload(item) for item in raw]
    return [h for h in out if h is not None]


def extract_scene(events: Sequence[dict], entity_map: Any = None) -> Scene:
    """Pull the static scene out of the header event and the entity map."""
    scene = Scene()
    header = next((e for e in events if e.get("board_id") is not None), None)
    if header is not None:
        for key in _SCENE_KEYS:
            value = header.get(key)
            if value is not None:
                setattr(scene, key, value)

    for info in (entity_map or {}).values():
        unit_id = _get(info, "unit_id")
        if not unit_id:
            continue
        scene.units.append(
            UnitSpec(
                unit_id=str(unit_id),
                static_unit_id=_get(info, "static_unit_id"),
                display_name=_get(info, "display_name"),
                team=_get(info, "team"),
                unit_type=_get(info, "unit_type"),
                is_boss=bool(_get(info, "is_boss", False)),
                initial_hp=int(_get(info, "initial_hp", 0) or 0),
                max_hp=int(_get(info, "max_hp", 0) or 0),
                attack=_get(info, "attack"),
                candidate_ids=list(_get(info, "native_predefined_candidate_ids", None) or []),
                spawn=Hex.from_payload(_get(info, "position")),
                footprint=_hexes(_get(info, "occupied_tiles")),
                footprint_orientation=int(_get(info, "footprint_orientation", 0) or 0),
            )
        )
    scene.units.sort(key=lambda u: u.unit_id)
    return scene


def _action_keyframe(event: dict) -> Keyframe | None:
    payload = event.get("payload") or {}
    action_type = payload.get("action_type")
    base = dict(
        seq=int(event.get("seq", 0) or 0),
        turn=int(event.get("turn", 0) or 0),
        phase=event.get("phase"),
        actor=event.get("source_id") or event.get("source"),
    )

    if action_type == "move":
        destination = Hex.from_payload(payload.get("position"))
        if destination is None:
            return None
        return Keyframe(kind="move", data={"to": destination}, **base)

    if action_type == "ability":
        return Keyframe(
            kind="ability",
            data={
                "ability_id": payload.get("ability_id"),
                # Already resolved to unit ids by the converter.
                "targets": list(payload.get("targets") or []),
            },
            **base,
        )

    return Keyframe(
        kind="action",
        data={"action_type": action_type},
        **base,
    )


def _lifecycle_keyframe(event: dict, kind: str) -> Keyframe:
    payload = event.get("payload") or {}
    source = event.get("source_id") or event.get("source")
    target = event.get("target_id") or event.get("target")
    data: dict[str, Any] = {}

    if kind == "death":
        # TRAP: source is the KILLER, target is the VICTIM. Name them.
        data = {"victim": target, "killer": source}
    elif kind == "spawn":
        data = {
            "unit_id": payload.get("unit_id") or target,
            "team": payload.get("team"),
            "unit_type": payload.get("unit_type"),
            "max_hp": payload.get("max_hp"),
            "current_hp": payload.get("current_hp"),
            "at": Hex.from_payload(payload.get("position")),
        }
    elif kind == "damage":
        breakdown = payload.get("damage_breakdown") or {}
        data = {
            "damage": payload.get("damage"),
            "final_damage": payload.get("final_damage"),
            "is_crit": bool(payload.get("is_crit", False)),
            "remaining_hp": breakdown.get("remaining_hp"),
            "was_overkill": breakdown.get("was_overkill"),
        }
    elif kind in ("effect_applied", "effect_expired"):
        data = {k: v for k, v in payload.items() if k != "raid_phase"}

    return Keyframe(
        seq=int(event.get("seq", 0) or 0),
        turn=int(event.get("turn", 0) or 0),
        kind=kind,
        phase=event.get("phase"),
        actor=source,
        target=target,
        data=data,
    )


def reduce_events(events: Iterable[dict], entity_map: Any = None) -> Timeline:
    """Pure reduction: OracleTrace events -> :class:`Timeline`."""
    events = list(events)
    keyframes: list[Keyframe] = []

    for event in events:
        event_type = event.get("type")
        if event_type == "action_executed":
            keyframe = _action_keyframe(event)
            if keyframe is not None:
                keyframes.append(keyframe)
        elif event_type in _LIFECYCLE_KINDS:
            keyframes.append(_lifecycle_keyframe(event, _LIFECYCLE_KINDS[event_type]))

    keyframes.sort(key=lambda kf: kf.seq)

    timeline = Timeline(scene=extract_scene(events, entity_map), keyframes=keyframes)
    counts: dict[str, int] = {}
    for keyframe in keyframes:
        counts[keyframe.kind] = counts.get(keyframe.kind, 0) + 1
    timeline.stats = {
        "events_in": len(events),
        "keyframes_out": len(keyframes),
        "turns": timeline.turns,
        "by_kind": counts,
    }
    return timeline


def build_timeline(replay_path: str | Path) -> Timeline:
    """Decode a ``.replay.txt`` via the engine and reduce it. Impure shell."""
    from .bridge import load_convert_replay

    replay_path = Path(replay_path)
    result = load_convert_replay()(replay_path)
    events = [json.loads(line) for line in result.lines]
    timeline = reduce_events(events, result.entity_map)
    timeline.source_replay = replay_path.name
    return timeline


def load_timeline(path: str | Path) -> Timeline:
    """Read a ``timeline.json`` back. No engine needed — renderers use this."""
    return Timeline.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def to_json(timeline: Timeline, *, indent: int | None = 2) -> str:
    """Serialise a timeline, unwrapping frozen dataclasses like Hex."""

    def default(obj: Any) -> Any:
        if is_dataclass(obj) and not isinstance(obj, type):
            return asdict(obj)
        raise TypeError(f"not serialisable: {type(obj).__name__}")

    return json.dumps(timeline.to_dict(), indent=indent, default=default)
