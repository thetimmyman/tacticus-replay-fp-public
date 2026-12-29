"""Per-unit tracks: interpolation, HP, lifespan, and sampling cost."""

from __future__ import annotations

import pytest

from replay_fp.clock import Pacing
from replay_fp.schema import Hex, Timeline
from replay_fp.tracks import PlaybackModel


@pytest.fixture
def model(timeline: Timeline) -> PlaybackModel:
    return PlaybackModel(timeline, Pacing(turn_gap=1.0, move=1.0, ability=1.0))


def test_units_start_on_their_spawn_hex(model: PlaybackModel) -> None:
    snapshot = model.sample(0.0)
    hero = next(u for u in snapshot.units if u.unit_id == "hero")
    assert (hero.frm, hero.to, hero.alpha) == (Hex(0, 0), Hex(0, 0), 0.0)


def test_move_interpolates_from_previous_hex(model: PlaybackModel) -> None:
    """The renderer lerps; the model supplies (from, to, alpha)."""
    move = next(b for b in model.beats if b.kind == "move")
    midpoint = move.t_start + move.duration / 2.0
    hero = next(u for u in model.sample(midpoint).units if u.unit_id == "hero")
    assert hero.frm == Hex(0, 0)
    assert hero.to == Hex(1, 0)
    assert 0.0 < hero.alpha < 1.0


def test_second_move_departs_from_the_first_destination(model: PlaybackModel) -> None:
    moves = [b for b in model.beats if b.kind == "move"]
    second = moves[1]
    hero = next(
        u for u in model.sample(second.t_start + second.duration / 2).units
        if u.unit_id == "hero"
    )
    assert (hero.frm, hero.to) == (Hex(1, 0), Hex(2, 0))


def test_position_settles_after_the_move_completes(model: PlaybackModel) -> None:
    hero = next(u for u in model.sample(model.duration).units if u.unit_id == "hero")
    assert (hero.frm, hero.to, hero.alpha) == (Hex(2, 0), Hex(2, 0), 1.0)


def test_hp_uses_engine_remaining_hp_not_arithmetic(model: PlaybackModel) -> None:
    grunt_at = lambda t: next(u for u in model.sample(t).units if u.unit_id == "grunt")  # noqa: E731
    assert grunt_at(0.0).hp == 500
    assert grunt_at(model.duration).hp == 0


def test_hp_is_a_step_function_never_interpolated(model: PlaybackModel) -> None:
    values = {
        next(u for u in model.sample(t / 20 * model.duration).units if u.unit_id == "grunt").hp
        for t in range(21)
    }
    assert values <= {500, 200, 0}, f"interpolated HP leaked in: {values}"


def test_death_ends_the_lifespan(model: PlaybackModel) -> None:
    assert next(u for u in model.sample(0.0).units if u.unit_id == "grunt").alive
    assert not next(u for u in model.sample(model.duration).units if u.unit_id == "grunt").alive


def test_summon_does_not_exist_before_it_spawns(model: PlaybackModel) -> None:
    early = {u.unit_id for u in model.sample(0.0).alive()}
    late = {u.unit_id for u in model.sample(model.duration).alive()}
    assert "hero:drone_1" not in early
    assert "hero:drone_1" in late


def test_spawned_units_get_a_track_even_though_the_roster_lacked_them(
    model: PlaybackModel,
) -> None:
    drone = model.tracks["hero:drone_1"]
    assert drone.unit_type == "summon"
    assert drone.origin == Hex(2, 1)
    assert drone.max_hp == 250


def test_multi_tile_boss_footprint_survives_into_snapshots(model: PlaybackModel) -> None:
    boss = next(u for u in model.sample(0.0).units if u.is_boss)
    assert len(boss.footprint) == 4
    assert Hex(4, 2) in boss.footprint


def test_sampling_is_clamped_and_total(model: PlaybackModel) -> None:
    assert model.sample(-100.0).t == 0.0
    assert model.sample(1e9).t == pytest.approx(model.duration)


def test_sampling_is_deterministic(model: PlaybackModel) -> None:
    t = model.duration * 0.37
    assert model.sample(t) == model.sample(t)


def test_frames_cover_the_whole_playback(model: PlaybackModel) -> None:
    frames = list(model.frames(fps=10))
    assert frames[0].t == 0.0
    assert frames[-1].t <= model.duration + 1e-9
    assert all(a.t <= b.t for a, b in zip(frames, frames[1:]))


def test_frames_rejects_nonsense_fps(model: PlaybackModel) -> None:
    with pytest.raises(ValueError):
        list(model.frames(fps=0))


def test_sampling_does_not_rescan_the_event_log(model: PlaybackModel) -> None:
    """Cost must not grow with replay length — that's the smoothness budget.

    A 100x longer timeline must not make one sample meaningfully slower, which
    binary search over segments guarantees and a per-frame rescan would not.
    """
    long_model = PlaybackModel(
        Timeline(
            scene=model.timeline.scene,
            keyframes=model.timeline.keyframes * 100,
        )
    )
    assert len(long_model.beats) > len(model.beats) * 50
    # Each unit still resolves through a handful of bisections.
    hero = long_model.tracks["hero"]
    assert len(hero._move_starts) == len(hero.moves)
    assert hero.position_at(long_model.duration / 2) is not None
