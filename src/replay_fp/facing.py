"""Which way each unit is looking, derived from what it did.

A replay never states facing. It states movement and targets, and those imply
it: you walk the way you are going, and you turn to hit what you are hitting.
Standing in the middle of a fight where every combatant faces due north reads
as broken in a way a static top-down grid never did.

Facing is baked as **unwrapped yaw keyframes** and lerped by the renderer, the
same contract as movement. Unwrapped matters: a unit turning from 170° to
-170° has moved 20°, but a renderer lerping the raw numbers spins it 340° the
long way round. Fixing that renderer-side means every renderer has to know,
and one of them will not. :func:`unwrap` fixes it once, here, where it is
tested.

Each turn is baked as a *pair* of keyframes — the old angle held until the
moment, the new one reached a beat later — so a straight lerp between
consecutive keys gives a quick turn and then stillness. A single keyframe per
change would have units rotating imperceptibly for the whole gap between
actions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .hexmap import world_from_even_q
from .schema import Hex

#: Yaw when there is nothing to look at and no history. Chosen so a lone unit
#: on an empty board still faces along the board rather than off its corner.
DEFAULT_YAW = 0.0

#: Below this, a "turn" is noise from two units sharing a hex.
_MIN_TURN_DEGREES = 1.0


def yaw_between(frm: Hex, to: Hex) -> float | None:
    """Compass yaw in degrees from one hex to another, or ``None`` if same.

    Uses the shared hex layout so facing agrees with the positions the renderer
    draws. Hex size cancels inside ``atan2``, so this is scale-independent and
    needs no configuration — a facing that depended on hex size would silently
    change when the board did.
    """
    a = world_from_even_q(frm.q, frm.r)
    b = world_from_even_q(to.q, to.r)
    dx, dz = b.x - a.x, b.z - a.z
    if dx == 0.0 and dz == 0.0:
        return None
    return math.degrees(math.atan2(dx, dz))


def unwrap(angles: list[float]) -> list[float]:
    """Rewrite angles so no consecutive pair differs by more than 180°.

    The result is no longer bounded to [-180, 180] — that is the point. A
    renderer can then lerp raw and always take the short way.
    """
    if not angles:
        return []
    out = [angles[0]]
    for angle in angles[1:]:
        previous = out[-1]
        delta = (angle - previous + 180.0) % 360.0 - 180.0
        out.append(previous + delta)
    return out


@dataclass(frozen=True, slots=True)
class FacingIntent:
    """A moment at which a unit had a reason to look somewhere."""

    t: float
    frm: Hex
    to: Hex


def build_facing(
    intents: list[FacingIntent],
    *,
    turn_time: float,
    initial: float | None = None,
) -> list[tuple[float, float]]:
    """Turn a unit's facing intents into lerp-ready ``(t, yaw)`` keyframes.

    Intents that imply no direction (target on the actor's own hex) are
    dropped rather than snapping the unit to an arbitrary angle, and so are
    turns too small to see.

    Overlapping turns are clamped so keyframe times stay strictly increasing:
    two actions inside ``turn_time`` of each other should end up pointing at
    the second target, not fight over the clock.
    """
    resolved: list[tuple[float, float]] = []
    current = DEFAULT_YAW if initial is None else initial
    for intent in sorted(intents, key=lambda i: i.t):
        yaw = yaw_between(intent.frm, intent.to)
        if yaw is None:
            continue
        delta = abs((yaw - current + 180.0) % 360.0 - 180.0)
        if delta < _MIN_TURN_DEGREES:
            continue
        resolved.append((intent.t, yaw))
        current = yaw

    if not resolved:
        return [(0.0, current)] if initial is not None else []

    # Hold the old angle up to the moment, reach the new one a beat later.
    keys: list[tuple[float, float]] = []
    previous = DEFAULT_YAW if initial is None else initial
    for t, yaw in resolved:
        start = max(t, keys[-1][0] if keys else 0.0)
        if not keys or start > keys[-1][0]:
            keys.append((start, previous))
        keys.append((start + turn_time, yaw))
        previous = yaw

    times = [t for t, _ in keys]
    angles = unwrap([a for _, a in keys])
    return _strictly_increasing(list(zip(times, angles)))


def _strictly_increasing(keys: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Nudge duplicate timestamps forward so binary search stays well-defined.

    Two keys at the same time make the lerp's denominator zero, and which one
    wins depends on the renderer's comparison. Neither is acceptable.
    """
    out: list[tuple[float, float]] = []
    for t, yaw in keys:
        if out and t <= out[-1][0]:
            t = out[-1][0] + 1e-4
        out.append((t, yaw))
    return out


def yaw_at(keys: list[tuple[float, float]], t: float) -> float:
    """Sample a facing track. Mirrors what the renderer does, for tests."""
    if not keys:
        return DEFAULT_YAW
    if t <= keys[0][0]:
        return keys[0][1]
    if t >= keys[-1][0]:
        return keys[-1][1]
    for index in range(1, len(keys)):
        t1, yaw1 = keys[index]
        if t <= t1:
            t0, yaw0 = keys[index - 1]
            span = t1 - t0
            alpha = 1.0 if span <= 0 else (t - t0) / span
            return yaw0 + (yaw1 - yaw0) * alpha
    return keys[-1][1]


def centroid(hexes: list[Hex]) -> Hex | None:
    """A representative hex for a group, for "face the enemy" at spawn."""
    if not hexes:
        return None
    return Hex(
        q=round(sum(h.q for h in hexes) / len(hexes)),
        r=round(sum(h.r for h in hexes) / len(hexes)),
    )
