"""Turn-based keyframes -> a continuous playback clock.

A replay has no wall-clock time: it has an ordered `seq` and a `turn`. Playback
needs seconds. This module assigns them.

Keyframes are grouped into **beats**. A beat is one readable moment — a hero
moves, or casts an ability and everything that ability caused resolves. Damage,
deaths and effect changes that follow an action belong *to* that action, so they
share its window instead of each costing its own slice of screen time. Without
this a 6-turn raid with 401 damage events plays for minutes of nothing.

Pacing is data, not policy: every duration is a field on :class:`Pacing`, so a
renderer can speed up, slow down, or scrub without the model changing shape.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .schema import Keyframe

#: Kinds that open a new beat.
_LEAD_KINDS = frozenset({"move", "ability", "action"})
#: Kinds that resolve *within* the beat they follow.
_RESOLVE_KINDS = frozenset({"damage", "death", "spawn", "effect_applied", "effect_expired"})


@dataclass(frozen=True, slots=True)
class Pacing:
    """Playback durations, in seconds. All of it tunable at render time."""

    #: Stillness before the first action, so the viewer can orient on the board
    #: before anything moves. Without it playback opens mid-swing.
    lead_in: float = 1.0
    turn_gap: float = 0.5
    move: float = 0.45
    ability: float = 0.9
    action: float = 0.3
    #: A beat stretches to fit its resolutions, but never beyond this.
    resolve_step: float = 0.06
    max_resolve: float = 0.9
    #: Orphan resolutions (no preceding action) still need a window.
    orphan: float = 0.12
    #: How long a unit takes to turn toward a target. Short enough to read as
    #: reacting, long enough not to look like a snap.
    turn_to_face: float = 0.22

    def lead_duration(self, kind: str) -> float:
        return {"move": self.move, "ability": self.ability}.get(kind, self.action)


@dataclass(slots=True)
class Beat:
    """One readable moment of playback."""

    index: int
    turn: int
    t_start: float
    duration: float
    lead: Keyframe | None
    events: list[Keyframe] = field(default_factory=list)

    @property
    def t_end(self) -> float:
        return self.t_start + self.duration

    @property
    def kind(self) -> str:
        return self.lead.kind if self.lead is not None else "resolve"

    def offset_at(self, position: int) -> float:
        """O(1) resolution time for event at ``position`` inside ``self.events``."""
        if not self.events or position < 0 or position >= len(self.events):
            return self.t_start
        head = self.t_start + self.duration * 0.5
        span = self.duration * 0.5
        share = span / max(len(self.events), 1)
        return head + share * position

    def offset_of(self, keyframe: Keyframe) -> float:
        """Absolute time at which a resolution inside this beat fires.

        Resolutions are spread across the second half of the beat so the cause
        (the swing, the cast) reads before the effect (the damage number).
        """
        if keyframe is self.lead or not self.events:
            return self.t_start
        for position, candidate in enumerate(self.events):
            if candidate is keyframe:
                return self.offset_at(position)
        try:
            position = self.events.index(keyframe)
        except ValueError:
            return self.t_start
        return self.offset_at(position)


def build_beats(keyframes: list[Keyframe], pacing: Pacing | None = None) -> list[Beat]:
    """Group ordered keyframes into timed beats."""
    pacing = pacing or Pacing()
    beats: list[Beat] = []
    cursor = pacing.lead_in
    current_turn: int | None = None
    current: Beat | None = None

    def close(beat: Beat | None) -> None:
        nonlocal cursor
        if beat is None:
            return
        resolve_time = min(len(beat.events) * pacing.resolve_step, pacing.max_resolve)
        beat.duration = max(beat.duration, beat.duration + resolve_time)
        cursor = beat.t_end
        beats.append(beat)

    for keyframe in keyframes:
        if keyframe.kind == "turn_start":
            close(current)
            current = None
            if current_turn is not None:
                cursor += pacing.turn_gap
            current_turn = keyframe.turn
            continue

        if keyframe.kind in _LEAD_KINDS:
            close(current)
            current = Beat(
                index=len(beats),
                turn=keyframe.turn,
                t_start=cursor,
                duration=pacing.lead_duration(keyframe.kind),
                lead=keyframe,
            )
            continue

        if keyframe.kind in _RESOLVE_KINDS:
            if current is None:
                # A resolution with no preceding action still has to happen.
                current = Beat(
                    index=len(beats),
                    turn=keyframe.turn,
                    t_start=cursor,
                    duration=pacing.orphan,
                    lead=None,
                )
            current.events.append(keyframe)

    close(current)
    for position, beat in enumerate(beats):
        beat.index = position
    return beats


def total_duration(beats: list[Beat]) -> float:
    return beats[-1].t_end if beats else 0.0
