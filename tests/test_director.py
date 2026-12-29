"""Camera framing, as properties rather than screenshots.

"Does it look good" is not testable. "Are both subjects on the same side of the
lens", "is the camera above the terrain", "does a Riptide across the board still
fit" are — and they are what actually goes wrong.
"""

from __future__ import annotations

import math

from replay_fp.clock import Pacing
from replay_fp.director import (
    MAX_DISTANCE,
    MIN_DISTANCE,
    MIN_EYE_CLEARANCE,
    SHOT_ESTABLISH,
    SHOT_OVER_SHOULDER,
    SHOT_TRACK,
    establish,
    frame,
)
from replay_fp.export import build_bundle
from replay_fp.hexmap import Vec3
from replay_fp.schema import Timeline

ORIGIN = Vec3(0.0, 0.0, 0.0)


def _distance(a: Vec3, b: Vec3) -> float:
    return math.dist(a.as_tuple(), b.as_tuple())


def _horizontal(a: Vec3, b: Vec3) -> float:
    return math.hypot(b.x - a.x, b.z - a.z)


# --- shot selection ---------------------------------------------------------


def test_an_actor_hitting_a_target_gets_an_over_the_shoulder() -> None:
    shot = frame(Vec3(0.0, 0.0, 0.0), [Vec3(10.0, 0.0, 0.0)], fallback=ORIGIN)
    assert shot.kind == SHOT_OVER_SHOULDER


def test_a_lone_subject_gets_a_tracking_shot() -> None:
    assert frame(Vec3(4.0, 0.0, 4.0), [], fallback=ORIGIN).kind == SHOT_TRACK
    assert frame(None, [Vec3(4.0, 0.0, 4.0)], fallback=ORIGIN).kind == SHOT_TRACK


def test_a_beat_naming_nobody_still_gets_a_real_shot() -> None:
    """Turn boundaries and unplaceable actors are a real case in this corpus.

    The alternative is a camera at the origin staring at nothing, which looks
    like a crash rather than a cut.
    """
    shot = frame(None, [], fallback=Vec3(20.0, 1.0, 20.0))
    assert shot.kind == SHOT_ESTABLISH
    assert _horizontal(shot.eye, shot.look) > MIN_DISTANCE


# --- framing geometry -------------------------------------------------------


def test_the_camera_sits_behind_the_actor_looking_at_the_target() -> None:
    """The shot has to read as "this hits that", which means both in frame and
    the actor nearer the lens."""
    actor, target = Vec3(0.0, 0.0, 0.0), Vec3(12.0, 0.0, 0.0)
    shot = frame(actor, [target], fallback=ORIGIN)
    assert _distance(shot.eye, actor) < _distance(shot.eye, target)
    # Eye, actor and target roughly colinear: the camera is on the far side of
    # the actor from the target, not off at a right angle.
    to_actor = (actor.x - shot.eye.x, actor.z - shot.eye.z)
    to_target = (target.x - shot.eye.x, target.z - shot.eye.z)
    cosine = (to_actor[0] * to_target[0] + to_actor[1] * to_target[1]) / (
        math.hypot(*to_actor) * math.hypot(*to_target)
    )
    assert cosine > 0.95


def test_both_subjects_are_in_front_of_the_camera() -> None:
    """A subject behind the lens is not in the shot, however close it is."""
    actor, target = Vec3(0.0, 0.0, 0.0), Vec3(8.0, 0.0, 6.0)
    shot = frame(actor, [target], fallback=ORIGIN)
    forward = (shot.look.x - shot.eye.x, shot.look.z - shot.eye.z)
    for subject in (actor, target):
        toward = (subject.x - shot.eye.x, subject.z - shot.eye.z)
        assert forward[0] * toward[0] + forward[1] * toward[1] > 0.0, subject


def test_the_camera_pulls_back_as_the_subjects_spread() -> None:
    close = frame(Vec3(0.0, 0.0, 0.0), [Vec3(3.0, 0.0, 0.0)], fallback=ORIGIN)
    far = frame(Vec3(0.0, 0.0, 0.0), [Vec3(25.0, 0.0, 0.0)], fallback=ORIGIN)
    assert _horizontal(far.eye, far.look) > _horizontal(close.eye, close.look)


def test_distance_is_clamped_at_both_ends() -> None:
    """Unclamped, two units on one hex put the camera inside a model, and a
    boss across the board puts it in orbit."""
    touching = frame(Vec3(0.0, 0.0, 0.0), [Vec3(0.5, 0.0, 0.0)], fallback=ORIGIN)
    assert _horizontal(touching.eye, touching.look) >= MIN_DISTANCE * 0.5

    # Standoff caps at MAX_DISTANCE behind the actor and the look-at caps at
    # half that in front, so the whole shot spans at most 1.5x whatever the
    # subjects are doing. Without the second cap the camera sits 34 m behind
    # someone and looks at a point 450 m past them, framing neither.
    sprawling = frame(Vec3(0.0, 0.0, 0.0), [Vec3(900.0, 0.0, 0.0)], fallback=ORIGIN)
    assert _horizontal(sprawling.eye, sprawling.look) <= MAX_DISTANCE * 1.5 + 1e-6


def test_the_camera_clears_the_terrain() -> None:
    """Boards run to 4 elevation levels; a shot inside a hill shows a hill."""
    shot = frame(Vec3(0.0, 0.0, 0.0), [Vec3(6.0, 0.0, 0.0)], fallback=ORIGIN, ground=9.0)
    assert shot.eye.y >= 9.0 + MIN_EYE_CLEARANCE
    wide = establish(Vec3(0.0, 0.0, 0.0), ground=40.0)
    assert wide.eye.y >= 40.0 + MIN_EYE_CLEARANCE


def test_the_camera_looks_above_the_floor() -> None:
    """Aimed at the ground between two pairs of boots, you see boots."""
    shot = frame(Vec3(0.0, 0.0, 0.0), [Vec3(6.0, 0.0, 0.0)], fallback=ORIGIN)
    assert shot.look.y > 0.0


def test_coincident_subjects_do_not_divide_by_zero() -> None:
    """Two units on one hex is legal — summons spawn onto their summoner."""
    shot = frame(Vec3(3.0, 0.0, 3.0), [Vec3(3.0, 0.0, 3.0)], fallback=ORIGIN)
    assert all(math.isfinite(v) for v in shot.eye.as_tuple())
    assert _distance(shot.eye, shot.look) > 1.0


def test_the_camera_is_never_exactly_on_its_own_look_at_point() -> None:
    """`look_at` throws on a zero-length basis rather than warning."""
    for targets in ([], [Vec3(0.0, 0.0, 0.0)], [Vec3(1.0, 0.0, 0.0)]):
        shot = frame(Vec3(0.0, 0.0, 0.0), targets, fallback=ORIGIN)
        assert _distance(shot.eye, shot.look) > 0.5


# --- as baked into the bundle -----------------------------------------------


def test_every_beat_carries_a_usable_shot(timeline: Timeline) -> None:
    bundle = build_bundle(timeline, pacing=Pacing())
    assert bundle["beats"]
    for beat in bundle["beats"]:
        shot = beat["shot"]
        assert len(shot["eye"]) == 3 and len(shot["look"]) == 3
        assert all(math.isfinite(v) for v in shot["eye"] + shot["look"])
        eye = Vec3(*shot["eye"])
        look = Vec3(*shot["look"])
        assert _distance(eye, look) > 0.5, beat


def test_a_unit_is_never_listed_as_its_own_target(timeline: Timeline) -> None:
    """A `move` keyframe names the mover as its target — true and useless.

    Framed over-the-shoulder it gives a zero-length aim vector and a camera
    pointing wherever the degenerate branch happened to choose.
    """
    for beat in build_bundle(timeline, pacing=Pacing())["beats"]:
        assert beat["actor"] not in beat["targets"], beat


def test_beats_that_hit_something_record_what(timeline: Timeline) -> None:
    beats = build_bundle(timeline, pacing=Pacing())["beats"]
    assert any(beat["targets"] for beat in beats), "no beat resolved a target"


def test_shots_stay_above_the_boards_highest_ground(timeline: Timeline) -> None:
    bundle = build_bundle(timeline, pacing=Pacing())
    elevations = bundle["board"]["elevations"] or [0]
    ground = max(elevations) * bundle["hex"]["elevation_step"]
    for beat in bundle["beats"]:
        assert beat["shot"]["eye"][1] >= ground + MIN_EYE_CLEARANCE - 1e-6, beat
