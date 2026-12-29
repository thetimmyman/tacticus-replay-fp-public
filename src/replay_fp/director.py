"""Beats are already a shot list. This turns them into camera positions.

Walking the board answers "what was it like to be there". It is a bad way to
*follow* a fight: the action is wherever you are not, and a 99-second replay is
88 beats of turning around. A director camera answers the other half — watch it
like a broadcast.

Every shot is **derived from the beat**, in pure functions over world positions,
so framing is unit-tested rather than eyeballed. The renderer receives an eye
and a look-at point and does nothing else.

Two decisions worth stating, because they are what make it watchable:

**It cuts, it does not fly.** Beats average about a second. Smoothly flying the
camera between 88 of them is nauseating and always arrives late; a broadcast
cuts, so this cuts, and each shot is locked off for its beat.

**Distance follows the subjects.** A shot framed at a fixed distance either
loses a Riptide across the board or presses into a hero's back. The camera pulls
back with the spread of what it has to show, and is clamped so it never ends up
inside a model or in orbit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .hexmap import Vec3

#: Shot kinds, chosen by what the beat contains.
SHOT_ESTABLISH = "establish"
SHOT_TRACK = "track"
SHOT_OVER_SHOULDER = "over-shoulder"

#: Camera distance is derived from subject spread, then clamped: closer than
#: this and you are inside a Space Marine, further and a hero is three pixels.
MIN_DISTANCE = 6.0
MAX_DISTANCE = 34.0
#: Multiplier on the spread between the subjects.
DISTANCE_PER_SPREAD = 1.35

#: How far above the subjects the eye sits, as a fraction of its distance.
#: Enough to see over the front rank without becoming a tactical map.
HEIGHT_RATIO = 0.42
#: Never closer than this to the ground, whatever the maths says.
MIN_EYE_CLEARANCE = 2.2
#: Aim above the feet — at a chest, not at the floor between them.
LOOK_HEIGHT = 1.5


@dataclass(frozen=True, slots=True)
class Shot:
    """One locked-off camera setup, held for the length of its beat."""

    eye: Vec3
    look: Vec3
    kind: str

    def to_dict(self) -> dict:
        return {
            "eye": [round(v, 4) for v in self.eye.as_tuple()],
            "look": [round(v, 4) for v in self.look.as_tuple()],
            "kind": self.kind,
        }


def _centroid(points: Sequence[Vec3]) -> Vec3:
    count = float(len(points))
    return Vec3(
        x=sum(p.x for p in points) / count,
        y=sum(p.y for p in points) / count,
        z=sum(p.z for p in points) / count,
    )


def _spread(points: Sequence[Vec3]) -> float:
    """Largest horizontal separation in the group. Height is not framing."""
    widest = 0.0
    for i, a in enumerate(points):
        for b in points[i + 1 :]:
            widest = max(widest, math.hypot(b.x - a.x, b.z - a.z))
    return widest


def _normalise(x: float, z: float) -> tuple[float, float]:
    length = math.hypot(x, z)
    if length < 1e-6:
        # Degenerate: actor and target on the same hex. Any direction is as
        # good as any other, so pick a fixed one rather than dividing by zero.
        return (0.0, 1.0)
    return (x / length, z / length)


def frame(
    actor: Vec3 | None,
    targets: Sequence[Vec3],
    *,
    fallback: Vec3,
    ground: float = 0.0,
) -> Shot:
    """Choose eye and look-at for one beat.

    ``fallback`` is used when the beat names nobody — a turn boundary, or an
    actor the converter could not place. That is a real case in this corpus, so
    it gets a real shot (the whole board) rather than a camera at the origin
    staring at nothing.

    ``ground`` is the highest terrain the shot must clear, so the camera does
    not end up inside a hill on a board with 4 elevation levels.
    """
    if actor is None and not targets:
        return _establish(fallback, ground=ground)

    subjects = [p for p in ([actor] if actor is not None else []) + list(targets)]
    focus = _centroid(subjects)
    distance = min(max(_spread(subjects) * DISTANCE_PER_SPREAD, MIN_DISTANCE), MAX_DISTANCE)

    if actor is not None and targets:
        # Over the shoulder: behind the actor, on the line through the target,
        # so both are in frame and you read the shot as "this hits that".
        aim = _centroid(list(targets))
        dx, dz = _normalise(aim.x - actor.x, aim.z - actor.z)
        eye = Vec3(
            x=actor.x - dx * distance,
            y=focus.y + distance * HEIGHT_RATIO,
            z=actor.z - dz * distance,
        )
        # The look-at is capped relative to the ACTOR, not left at the midpoint.
        #
        # Standoff is clamped to MAX_DISTANCE, but the midpoint is not: aim at
        # a target far enough away and the camera ends up 34 m behind someone
        # while looking at a point 450 m past them, with neither subject in
        # frame. When the pair cannot both be framed, the actor wins and the
        # camera looks along the line of the action.
        reach = min(_spread(subjects) * 0.5, MAX_DISTANCE * 0.5)
        focus = Vec3(
            x=actor.x + dx * reach,
            y=focus.y,
            z=actor.z + dz * reach,
        )
        kind = SHOT_OVER_SHOULDER
    else:
        # One subject: stand off it at an angle rather than dead-on, which
        # reads as a security camera.
        subject = subjects[0]
        eye = Vec3(
            x=subject.x - distance * 0.72,
            y=subject.y + distance * HEIGHT_RATIO,
            z=subject.z - distance * 0.72,
        )
        kind = SHOT_TRACK

    return Shot(
        eye=Vec3(x=eye.x, y=max(eye.y, ground + MIN_EYE_CLEARANCE), z=eye.z),
        look=Vec3(x=focus.x, y=focus.y + LOOK_HEIGHT, z=focus.z),
        kind=kind,
    )


def _establish(centre: Vec3, *, ground: float = 0.0) -> Shot:
    """The whole board, from a corner. Used when a beat names nobody."""
    distance = MAX_DISTANCE
    return Shot(
        eye=Vec3(
            x=centre.x - distance * 0.62,
            y=max(centre.y + distance * 0.55, ground + MIN_EYE_CLEARANCE),
            z=centre.z - distance * 0.62,
        ),
        look=Vec3(x=centre.x, y=centre.y + LOOK_HEIGHT, z=centre.z),
        kind=SHOT_ESTABLISH,
    )


def establish(centre: Vec3, *, ground: float = 0.0) -> Shot:
    """Public wide shot, for the opening beat and for empty boards."""
    return _establish(centre, ground=ground)
