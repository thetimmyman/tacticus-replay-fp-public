"""Per-unit tracks and O(log n) sampling.

The timeline is an event log. A renderer asks a different question, sixty times
a second: *where is every unit right now, and how much health does it have?*
Re-scanning the event list per frame is the obvious wrong answer.

So we invert it once, up front, into per-unit tracks — movement segments, an HP
step function, and a lifespan — and sample them with binary search. Sampling
cost is independent of replay length, which is what "runs smoothly" has to mean.

Movement is returned as ``(from, to, alpha)`` rather than a world position on
purpose: interpolation belongs to the renderer, which knows its own hex size,
elevation scale and easing. The model stays engine-agnostic.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from typing import Iterable

from .clock import Beat, Pacing, build_beats, total_duration
from .facing import DEFAULT_YAW, FacingIntent, build_facing, centroid, yaw_at, yaw_between
from .schema import Hex, Keyframe, Timeline, UnitSpec


@dataclass(frozen=True, slots=True)
class MoveSegment:
    """A position change over time.

    ``kind`` distinguishes a walk from a relocation. NPCs and summons respawn
    mid-battle, often somewhere other than where they first stood — that is a
    teleport, not a stroll, and a renderer must pop the unit in rather than
    slide it across the board. Zero-duration by construction.
    """

    t_start: float
    t_end: float
    frm: Hex
    to: Hex
    kind: str = "move"

    @property
    def is_relocation(self) -> bool:
        return self.kind == "spawn"

    def alpha_at(self, t: float) -> float:
        if t <= self.t_start:
            return 0.0
        if t >= self.t_end or self.t_end <= self.t_start:
            return 1.0
        return (t - self.t_start) / (self.t_end - self.t_start)


@dataclass(slots=True)
class UnitTrack:
    """Everything time-varying about one unit, pre-inverted for sampling."""

    unit_id: str
    team: str | None = None
    unit_type: str | None = None
    static_unit_id: str | None = None
    is_boss: bool = False
    max_hp: int = 0
    origin: Hex | None = None
    footprint: list[Hex] = field(default_factory=list)
    spawn_t: float = 0.0
    death_t: float | None = None
    moves: list[MoveSegment] = field(default_factory=list)
    #: Monotonic-in-time (t, hp) step function.
    hp_points: list[tuple[float, int]] = field(default_factory=list)
    #: Unwrapped ``(t, yaw°)`` keyframes — lerp raw, always takes the short way.
    facing: list[tuple[float, float]] = field(default_factory=list)
    _move_starts: list[float] = field(default_factory=list, repr=False)
    _hp_times: list[float] = field(default_factory=list, repr=False)

    def index(self) -> None:
        """Build the binary-search indices. Call once, after mutation."""
        self.moves.sort(key=lambda s: s.t_start)
        self.hp_points.sort(key=lambda p: p[0])
        self._move_starts = [s.t_start for s in self.moves]
        self._hp_times = [p[0] for p in self.hp_points]

    def yaw_at(self, t: float) -> float:
        return yaw_at(self.facing, t)

    def alive_at(self, t: float) -> bool:
        if t < self.spawn_t:
            return False
        return self.death_t is None or t < self.death_t

    def position_at(self, t: float) -> tuple[Hex, Hex, float] | None:
        """Return ``(from, to, alpha)`` — the renderer interpolates."""
        if self.origin is None and not self.moves:
            return None
        position = bisect_right(self._move_starts, t) - 1
        if position < 0:
            start = self.origin or self.moves[0].frm
            return (start, start, 0.0)
        segment = self.moves[position]
        if t >= segment.t_end:
            return (segment.to, segment.to, 1.0)
        return (segment.frm, segment.to, segment.alpha_at(t))

    def hp_at(self, t: float) -> int:
        if not self.hp_points:
            return self.max_hp
        position = bisect_right(self._hp_times, t) - 1
        if position < 0:
            return self.max_hp
        return self.hp_points[position][1]


@dataclass(frozen=True, slots=True)
class UnitSnapshot:
    unit_id: str
    frm: Hex
    to: Hex
    alpha: float
    hp: int
    max_hp: int
    alive: bool
    team: str | None
    unit_type: str | None
    static_unit_id: str | None
    is_boss: bool
    footprint: tuple[Hex, ...]


@dataclass(frozen=True, slots=True)
class Snapshot:
    """The complete renderable state at one instant."""

    t: float
    turn: int
    beat_index: int
    units: tuple[UnitSnapshot, ...]

    def alive(self) -> tuple[UnitSnapshot, ...]:
        return tuple(u for u in self.units if u.alive)


class PlaybackModel:
    """Timeline + pacing -> sampleable playback."""

    def __init__(self, timeline: Timeline, pacing: Pacing | None = None) -> None:
        self.timeline = timeline
        self.pacing = pacing or Pacing()
        self.beats: list[Beat] = build_beats(timeline.keyframes, self.pacing)
        self.duration: float = total_duration(self.beats)
        self.tracks: dict[str, UnitTrack] = _build_tracks(
            timeline.scene.units, self.beats, self.pacing
        )
        self._beat_starts = [b.t_start for b in self.beats]

    def beat_at(self, t: float) -> Beat | None:
        if not self.beats:
            return None
        position = bisect_right(self._beat_starts, t) - 1
        return self.beats[max(position, 0)]

    def sample(self, t: float) -> Snapshot:
        """Full state at time ``t``. O(units * log segments)."""
        t = max(0.0, min(t, self.duration))
        beat = self.beat_at(t)
        units: list[UnitSnapshot] = []
        for track in self.tracks.values():
            position = track.position_at(t)
            if position is None:
                continue
            frm, to, alpha = position
            units.append(
                UnitSnapshot(
                    unit_id=track.unit_id,
                    frm=frm,
                    to=to,
                    alpha=alpha,
                    hp=track.hp_at(t),
                    max_hp=track.max_hp,
                    alive=track.alive_at(t),
                    team=track.team,
                    unit_type=track.unit_type,
                    static_unit_id=track.static_unit_id,
                    is_boss=track.is_boss,
                    footprint=tuple(track.footprint),
                )
            )
        units.sort(key=lambda u: u.unit_id)
        return Snapshot(
            t=t,
            turn=beat.turn if beat else 0,
            beat_index=beat.index if beat else -1,
            units=tuple(units),
        )

    def frames(self, fps: float = 30.0) -> Iterable[Snapshot]:
        """Uniformly sampled snapshots — for headless preview and testing."""
        if fps <= 0:
            raise ValueError("fps must be positive")
        step = 1.0 / fps
        count = int(self.duration / step) + 1
        for index in range(count):
            yield self.sample(index * step)


def _track_from_spec(spec: UnitSpec) -> UnitTrack:
    return UnitTrack(
        unit_id=spec.unit_id,
        team=spec.team,
        unit_type=spec.unit_type,
        static_unit_id=spec.static_unit_id,
        is_boss=spec.is_boss,
        max_hp=spec.max_hp or spec.initial_hp,
        origin=spec.spawn,
        footprint=list(spec.footprint),
        spawn_t=0.0,
    )


def _apply_damage(track: UnitTrack, keyframe: Keyframe, t: float) -> None:
    """Prefer the engine's authoritative ``remaining_hp`` over arithmetic."""
    remaining = keyframe.data.get("remaining_hp")
    if remaining is None:
        previous = track.hp_points[-1][1] if track.hp_points else track.max_hp
        dealt = keyframe.data.get("final_damage") or keyframe.data.get("damage") or 0
        remaining = max(previous - int(dealt), 0)
    track.hp_points.append((t, int(remaining)))


def _build_tracks(
    specs: list[UnitSpec], beats: list[Beat], pacing: Pacing | None = None
) -> dict[str, UnitTrack]:
    tracks: dict[str, UnitTrack] = {s.unit_id: _track_from_spec(s) for s in specs}
    #: Where each unit currently stands, as we walk time forward.
    cursor: dict[str, Hex | None] = {uid: t.origin for uid, t in tracks.items()}
    #: Every moment a unit had a reason to look somewhere, in time order.
    intents: dict[str, list[FacingIntent]] = {}

    def look(actor: str | None, target: str | None, t: float) -> bool:
        """Record "actor turned toward target", if both are somewhere."""
        if not actor or not target or actor == target:
            return False
        here, there = cursor.get(actor), cursor.get(target)
        if here is None or there is None:
            return False
        intents.setdefault(actor, []).append(FacingIntent(t=t, frm=here, to=there))
        return True

    for beat in beats:
        lead = beat.lead
        if lead is not None and lead.kind == "move" and lead.actor:
            track = tracks.get(lead.actor)
            destination = lead.data.get("to")
            if track is not None and isinstance(destination, Hex):
                start = cursor.get(lead.actor) or track.origin or destination
                track.moves.append(
                    MoveSegment(
                        t_start=beat.t_start,
                        t_end=beat.t_start + beat.duration,
                        frm=start,
                        to=destination,
                    )
                )
                # You walk the way you are going. Turn as the step begins, so
                # the unit is facing its path rather than sliding sideways.
                intents.setdefault(lead.actor, []).append(
                    FacingIntent(t=beat.t_start, frm=start, to=destination)
                )
                cursor[lead.actor] = destination

        # Turning to face a target belongs to the *start* of the beat — the
        # swing reads as aimed only if the turn precedes it. Ability targets
        # are pre-resolved by the reducer; damage is the fallback for actions
        # that name no target of their own.
        aimed = False
        if lead is not None and lead.actor and lead.kind in ("ability", "action"):
            for target in lead.data.get("targets") or []:
                if look(lead.actor, str(target), beat.t_start):
                    aimed = True
                    break

        for position, event in enumerate(beat.events):
            if not aimed and event.kind == "damage" and event.actor:
                aimed = look(event.actor, event.target, beat.t_start)
            t = beat.offset_at(position)

            if event.kind == "spawn":
                unit_id = event.data.get("unit_id") or event.target
                if not unit_id:
                    continue
                at = event.data.get("at")
                track = tracks.get(unit_id)
                if track is None:
                    track = UnitTrack(
                        unit_id=unit_id,
                        team=event.data.get("team"),
                        unit_type=event.data.get("unit_type"),
                        max_hp=int(event.data.get("max_hp") or 0),
                        origin=at if isinstance(at, Hex) else None,
                        footprint=[at] if isinstance(at, Hex) else [],
                    )
                    tracks[unit_id] = track
                track.spawn_t = t
                if isinstance(at, Hex):
                    track.origin = track.origin or at
                    # A (re)spawn PLACES the unit. Roster units carry a stale
                    # entity_map position, so without this segment they render
                    # at their original hex until they next move.
                    track.moves.append(
                        MoveSegment(t_start=t, t_end=t, frm=at, to=at, kind="spawn")
                    )
                    cursor[unit_id] = at
                continue

            if event.kind == "damage":
                track = tracks.get(event.target or "")
                if track is not None:
                    _apply_damage(track, event, t)
                continue

            if event.kind == "death":
                victim = event.data.get("victim") or event.target
                track = tracks.get(victim or "")
                if track is not None and track.death_t is None:
                    track.death_t = t

    _assign_facing(tracks, intents, pacing or Pacing())
    for track in tracks.values():
        track.index()
    return tracks


def _assign_facing(
    tracks: dict[str, UnitTrack],
    intents: dict[str, list[FacingIntent]],
    pacing: Pacing,
) -> None:
    """Attach each unit's facing track, starting it pointed at the enemy.

    Opening with everyone facing due north makes a deployment read as a parade
    rather than a standoff, and it is the first thing you notice standing on
    the board. The starting angle is derived, not authored: look at where the
    other side is.
    """
    origins: dict[str | None, list[Hex]] = {}
    for track in tracks.values():
        if track.origin is not None:
            origins.setdefault(track.team, []).append(track.origin)

    for unit_id, track in tracks.items():
        opposing = [h for team, hexes in origins.items() if team != track.team for h in hexes]
        enemy = centroid(opposing)
        initial = DEFAULT_YAW
        if enemy is not None and track.origin is not None:
            initial = yaw_between(track.origin, enemy) or DEFAULT_YAW
        track.facing = build_facing(
            intents.get(unit_id, []),
            turn_time=pacing.turn_to_face,
            initial=initial,
        )
