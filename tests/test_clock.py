"""Beats turn an ordered event log into readable, timed moments."""

from __future__ import annotations

import pytest

from replay_fp.clock import Pacing, build_beats, total_duration
from replay_fp.schema import Hex, Keyframe, Timeline


def test_beats_are_monotonic_and_non_overlapping(timeline: Timeline) -> None:
    beats = build_beats(timeline.keyframes)
    assert beats
    for earlier, later in zip(beats, beats[1:]):
        assert earlier.t_end <= later.t_start + 1e-9
        assert earlier.duration > 0


def test_damage_rides_the_ability_that_caused_it(timeline: Timeline) -> None:
    """401 damage events must not each buy their own slice of screen time."""
    beats = build_beats(timeline.keyframes)
    ability = next(b for b in beats if b.kind == "ability")
    assert [kf.kind for kf in ability.events] == ["damage"]


def test_death_resolves_inside_the_beat_that_dealt_it(timeline: Timeline) -> None:
    beats = build_beats(timeline.keyframes)
    kinds = {kf.kind for b in beats for kf in b.events}
    assert {"damage", "death", "spawn"} <= kinds
    # No beat is *led* by a resolution when an action preceded it.
    assert all(b.lead is not None for b in beats)


def test_turn_gap_is_inserted_between_turns(timeline: Timeline) -> None:
    tight = build_beats(timeline.keyframes, Pacing(turn_gap=0.0))
    spaced = build_beats(timeline.keyframes, Pacing(turn_gap=5.0))
    # One turn boundary in the fixture => exactly one gap.
    assert total_duration(spaced) == pytest.approx(total_duration(tight) + 5.0)


def test_first_turn_start_does_not_prepend_a_gap(timeline: Timeline) -> None:
    beats = build_beats(timeline.keyframes, Pacing(turn_gap=9.0, lead_in=0.0))
    assert beats[0].t_start == pytest.approx(0.0)


def test_lead_in_holds_the_board_still_before_the_first_action(timeline: Timeline) -> None:
    """Playback must open on a readable board, not mid-swing."""
    beats = build_beats(timeline.keyframes, Pacing(lead_in=2.0))
    assert beats[0].t_start == pytest.approx(2.0)


def test_resolutions_land_in_the_second_half_of_their_beat(timeline: Timeline) -> None:
    beats = build_beats(timeline.keyframes)
    ability = next(b for b in beats if b.kind == "ability")
    damage = ability.events[0]
    assert ability.offset_of(damage) >= ability.t_start + ability.duration * 0.5


def test_orphan_resolution_still_gets_a_window() -> None:
    """Damage with no preceding action must not be silently dropped."""
    keyframes = [
        Keyframe(seq=1, turn=1, kind="turn_start"),
        Keyframe(seq=2, turn=1, kind="damage", target="x", data={"final_damage": 5}),
    ]
    beats = build_beats(keyframes)
    assert len(beats) == 1
    assert beats[0].lead is None
    assert beats[0].events[0].kind == "damage"
    assert beats[0].duration > 0


def test_pacing_scales_playback(timeline: Timeline) -> None:
    slow = total_duration(build_beats(timeline.keyframes, Pacing(move=2.0, ability=4.0)))
    fast = total_duration(build_beats(timeline.keyframes, Pacing(move=0.1, ability=0.1)))
    assert slow > fast


def test_beat_indices_are_dense_and_ordered(timeline: Timeline) -> None:
    beats = build_beats(timeline.keyframes)
    assert [b.index for b in beats] == list(range(len(beats)))


def test_empty_timeline_has_zero_duration() -> None:
    assert total_duration(build_beats([])) == 0.0


def test_turn_start_alone_produces_no_beats() -> None:
    beats = build_beats([Keyframe(seq=1, turn=1, kind="turn_start")])
    assert beats == []


def test_move_beat_carries_its_destination(timeline: Timeline) -> None:
    beats = build_beats(timeline.keyframes)
    move = next(b for b in beats if b.kind == "move")
    assert move.lead is not None
    assert move.lead.data["to"] == Hex(1, 0)
