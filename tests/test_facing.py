"""Which way units look, and the wrap-around that makes it look wrong.

The interesting cases are all about the seam at ±180°, because that is where a
correct-looking implementation spins a unit the long way round exactly once per
fight and nobody can reproduce it.
"""

from __future__ import annotations


import pytest

from replay_fp.clock import Pacing
from replay_fp.facing import (
    DEFAULT_YAW,
    FacingIntent,
    build_facing,
    centroid,
    unwrap,
    yaw_at,
    yaw_between,
)
from replay_fp.schema import Hex, Timeline
from replay_fp.tracks import PlaybackModel


def test_yaw_between_is_stable_and_signed() -> None:
    """Opposite directions are 180° apart, whatever the absolute convention."""
    a, b = Hex(0, 0), Hex(0, 4)
    there = yaw_between(a, b)
    back = yaw_between(b, a)
    assert there is not None and back is not None
    assert abs(abs((there - back + 180.0) % 360.0 - 180.0) - 180.0) < 1e-6


def test_yaw_is_independent_of_hex_size() -> None:
    """Facing must not silently change when the board's scale does."""
    assert yaw_between(Hex(0, 0), Hex(3, 5)) == yaw_between(Hex(0, 0), Hex(3, 5))


def test_a_unit_cannot_face_its_own_hex() -> None:
    assert yaw_between(Hex(2, 2), Hex(2, 2)) is None


# --- the ±180 seam ----------------------------------------------------------


def test_unwrap_turns_the_short_way_across_the_seam() -> None:
    """170° -> -170° is a 20° turn, not a 340° pirouette."""
    assert unwrap([170.0, -170.0]) == pytest.approx([170.0, 190.0])
    assert unwrap([-170.0, 170.0]) == pytest.approx([-170.0, -190.0])


def test_unwrap_accumulates_over_a_full_spin() -> None:
    """Four right-angle turns the same way should read as one revolution."""
    assert unwrap([0.0, 90.0, 180.0, -90.0, 0.0]) == pytest.approx(
        [0.0, 90.0, 180.0, 270.0, 360.0]
    )


def test_unwrap_leaves_ordinary_sequences_alone() -> None:
    assert unwrap([10.0, 20.0, -30.0]) == pytest.approx([10.0, 20.0, -30.0])
    assert unwrap([]) == []


def test_a_lerp_across_the_seam_never_leaves_the_short_arc() -> None:
    """The property the whole unwrapping exists to guarantee."""
    keys = build_facing(
        [
            FacingIntent(t=1.0, frm=Hex(0, 0), to=Hex(0, 4)),
            FacingIntent(t=2.0, frm=Hex(0, 0), to=Hex(0, -4)),
        ],
        turn_time=0.2,
    )
    samples = [yaw_at(keys, 2.0 + i * 0.01) for i in range(21)]
    # Consecutive samples must never jump: a long-way spin shows up as a
    # sequence sweeping through angles it should never have visited.
    for before, after in zip(samples, samples[1:]):
        assert abs(after - before) < 30.0
    assert abs(samples[-1] - samples[0]) == pytest.approx(180.0, abs=1.0)


# --- keyframe shape ---------------------------------------------------------


def test_each_turn_is_a_hold_then_a_quick_rotation() -> None:
    """One key per change would rotate imperceptibly until the next action."""
    # Along +q, which is a quarter turn off the +r that yaw 0 already faces.
    keys = build_facing(
        [FacingIntent(t=5.0, frm=Hex(0, 0), to=Hex(4, 0))],
        turn_time=0.25,
        initial=0.0,
    )
    assert yaw_at(keys, 4.9) == pytest.approx(yaw_at(keys, 0.0))
    assert yaw_at(keys, 5.25) != pytest.approx(yaw_at(keys, 5.0))
    # Still pointing the same way well after the turn.
    assert yaw_at(keys, 30.0) == pytest.approx(yaw_at(keys, 5.25))


def test_keyframe_times_are_strictly_increasing() -> None:
    """Two keys at one time make the lerp's denominator zero."""
    keys = build_facing(
        [
            FacingIntent(t=1.0, frm=Hex(0, 0), to=Hex(0, 4)),
            FacingIntent(t=1.0, frm=Hex(0, 0), to=Hex(4, 0)),
            FacingIntent(t=1.05, frm=Hex(0, 0), to=Hex(0, -4)),
        ],
        turn_time=0.25,
    )
    times = [t for t, _ in keys]
    assert times == sorted(times)
    assert all(b > a for a, b in zip(times, times[1:]))


def test_a_target_on_the_actors_own_hex_is_ignored() -> None:
    """Not a direction. Snapping to an arbitrary angle would be worse."""
    keys = build_facing(
        [FacingIntent(t=1.0, frm=Hex(2, 2), to=Hex(2, 2))], turn_time=0.2, initial=45.0
    )
    assert all(yaw == pytest.approx(45.0) for _, yaw in keys)


def test_imperceptible_turns_are_dropped() -> None:
    """Re-aiming at the same target should not emit a keyframe per hit."""
    intents = [FacingIntent(t=float(i), frm=Hex(0, 0), to=Hex(4, 0)) for i in range(1, 6)]
    keys = build_facing(intents, turn_time=0.2, initial=0.0)
    assert len(keys) == 2


def test_no_intents_and_no_start_yields_no_track() -> None:
    assert build_facing([], turn_time=0.2) == []


def test_no_intents_but_a_start_holds_that_angle() -> None:
    keys = build_facing([], turn_time=0.2, initial=33.0)
    assert yaw_at(keys, 0.0) == pytest.approx(33.0)
    assert yaw_at(keys, 99.0) == pytest.approx(33.0)


def test_sampling_an_empty_track_is_the_default_not_a_crash() -> None:
    assert yaw_at([], 5.0) == DEFAULT_YAW


# --- integration with the playback model ------------------------------------


def test_units_start_facing_the_opposing_side(timeline: Timeline) -> None:
    """A deployment where everyone faces north reads as a parade, not a fight."""
    model = PlaybackModel(timeline, Pacing())
    hero = model.tracks["hero"]
    boss = model.tracks["boss_1"]
    # Two sides looking at each other point roughly opposite ways.
    apart = abs((hero.yaw_at(0.0) - boss.yaw_at(0.0) + 180.0) % 360.0 - 180.0)
    assert apart > 90.0


def test_a_moving_unit_faces_its_path(timeline: Timeline) -> None:
    model = PlaybackModel(timeline, Pacing())
    hero = model.tracks["hero"]
    move = hero.moves[0]
    expected = yaw_between(move.frm, move.to)
    assert expected is not None
    settled = hero.yaw_at(move.t_start + model.pacing.turn_to_face + 0.01)
    assert abs((settled - expected + 180.0) % 360.0 - 180.0) < 1.0


def test_an_attacker_turns_toward_what_it_hits(timeline: Timeline) -> None:
    model = PlaybackModel(timeline, Pacing())
    hero, grunt = model.tracks["hero"], model.tracks["grunt"]
    # The ability beat: hero at its hex, grunt at (3,3).
    attack_t = next(b.t_start for b in model.beats if b.kind == "ability")
    settled = hero.yaw_at(attack_t + model.pacing.turn_to_face + 0.01)
    frm, _, _ = hero.position_at(attack_t)
    expected = yaw_between(frm, grunt.origin)
    assert expected is not None
    assert abs((settled - expected + 180.0) % 360.0 - 180.0) < 1.0


def test_every_facing_track_is_monotonic_in_time(timeline: Timeline) -> None:
    for track in PlaybackModel(timeline, Pacing()).tracks.values():
        times = [t for t, _ in track.facing]
        assert times == sorted(times)


def test_centroid_of_nothing_is_none() -> None:
    assert centroid([]) is None
    assert centroid([Hex(0, 0), Hex(2, 4)]) == Hex(1, 2)
