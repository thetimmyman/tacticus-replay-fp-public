"""Skeletons and skin weights.

Two acceptance properties, and the difference between them matters: skinning a
mesh in its rest pose must reproduce the mesh (`rest_error`), and the
reconstructed hierarchy must agree with the bind poses Unity shipped
(`bind_residual`). The first is trivially true once binds are derived from the
rest pose, so only the second can still tell a correct rig from a plausible one.
"""

from __future__ import annotations

import pytest

from replay_fp.skinning import (
    INFLUENCES,
    Bone,
    Skeleton,
    SkinWeights,
    align_to_binds,
    bind_residual,
    build_skeleton,
    deform,
    derive_binds,
    pose_locals,
    remap_weights,
    rest_error,
    skin_matrices,
)
from replay_fp.transform3d import IDENTITY, from_trs, inverse, multiply

NO_ROT = (0.0, 0.0, 0.0, 1.0)
UNIT = (1.0, 1.0, 1.0)


def _chain(*offsets: float) -> tuple[Skeleton, list[int]]:
    """A straight chain of bones, each offset from its parent along Y."""
    locals_ = [((0.0, o, 0.0), NO_ROT, UNIT) for o in offsets]
    parents = [i - 1 for i in range(len(offsets))]
    binds = [IDENTITY] * len(offsets)
    hashes = list(range(100, 100 + len(offsets)))
    names = [f"b{i}" for i in range(len(offsets))]
    skeleton, remap = build_skeleton(locals_, parents, binds, hashes, names)
    return skeleton, remap


# --- hierarchy --------------------------------------------------------------


def test_bones_are_reordered_so_parents_come_first() -> None:
    """Unity's bone list is usually parents-first and not always.

    Composing a child before its parent is wrong only for the bones that happen
    to be out of order — the worst kind of wrong, because most of the model
    looks fine.
    """
    # Child at index 0, parent at index 1.
    locals_ = [((0.0, 1.0, 0.0), NO_ROT, UNIT), ((0.0, 5.0, 0.0), NO_ROT, UNIT)]
    skeleton, remap = build_skeleton(locals_, [1, -1], [IDENTITY] * 2, [1, 2], ["child", "parent"])
    assert [b.name for b in skeleton.bones] == ["parent", "child"]
    assert skeleton.bones[0].parent == -1
    assert skeleton.bones[1].parent == 0
    assert remap == [1, 0]


def test_globals_compose_down_the_chain() -> None:
    skeleton, _ = _chain(0.0, 10.0, 10.0)
    globals_ = skeleton.rest_globals()
    assert globals_[2][7] == pytest.approx(20.0)  # translation Y of the tip


def test_a_pre_transform_composes_between_parent_and_child() -> None:
    """`place` carries the whole skeleton into metre space through `pre`."""
    lift = from_trs((0.0, 100.0, 0.0), NO_ROT, UNIT)
    skeleton = Skeleton(
        (
            Bone("root", -1, (0.0, 0.0, 0.0), NO_ROT, UNIT, IDENTITY, 1),
            Bone("child", 0, (0.0, 1.0, 0.0), NO_ROT, UNIT, IDENTITY, 2, pre=lift),
        )
    )
    globals_ = skeleton.rest_globals()
    assert globals_[1][7] == pytest.approx(101.0)


def test_a_cycle_cannot_hang_the_ordering() -> None:
    """Scene graphs cannot contain cycles; corrupt data can."""
    locals_ = [((0.0, 0.0, 0.0), NO_ROT, UNIT)] * 2
    skeleton, _ = build_skeleton(locals_, [1, 0], [IDENTITY] * 2, [1, 2], ["a", "b"])
    assert len(skeleton) == 2


# --- bind poses -------------------------------------------------------------


def test_rest_skinning_reproduces_the_mesh() -> None:
    """Proves the weights and bone indices line up. Nothing more: with derived
    binds, `global · bind` is the identity at rest for ANY hierarchy."""
    skeleton, _ = _chain(0.0, 10.0, 10.0)
    corrected = derive_binds(skeleton)
    positions = (0.0, 5.0, 0.0, 1.0, 15.0, 2.0, -3.0, 20.0, 1.0)
    weights = SkinWeights(
        bones=(0, 1, 0, 0, 1, 2, 0, 0, 2, 0, 0, 0),
        weights=(0.5, 0.5, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
    )
    assert rest_error(positions, weights, corrected) < 1e-9


def test_derived_binds_undo_the_rest_pose_exactly() -> None:
    skeleton, _ = _chain(0.0, 10.0, 10.0)
    derived = derive_binds(skeleton)
    for bone, global_ in zip(derived.bones, derived.rest_globals()):
        assert multiply(global_, bone.bind) == pytest.approx(IDENTITY, abs=1e-9)


def test_the_bind_residual_is_constant_for_a_correct_hierarchy() -> None:
    """Unity's bind is `bone.worldToLocal · renderer.localToWorld`, so across
    one renderer's bones `global_rest · bind` is that renderer's transform —
    the same for every bone, whatever it happens to be."""
    skeleton, _ = _chain(0.0, 10.0, 10.0)
    offset = from_trs((0.0, 150.0, 0.0), NO_ROT, UNIT)
    shipped = [multiply(inverse(g), offset) for g in skeleton.rest_globals()]
    assert bind_residual(skeleton, [0, 1, 2], shipped) == pytest.approx(0.0, abs=1e-9)


def test_the_bind_residual_catches_a_joint_in_the_wrong_place() -> None:
    """The only check that survives `derive_binds`, and the one that would have
    caught 56 animated joints missing from a weapon's bone list."""
    skeleton, _ = _chain(0.0, 10.0, 10.0)
    shipped = [inverse(g) for g in skeleton.rest_globals()]
    shipped[2] = multiply(shipped[2], from_trs((0.0, 7.0, 0.0), NO_ROT, UNIT))
    assert bind_residual(skeleton, [0, 1, 2], shipped) > 1.0


# --- weights ----------------------------------------------------------------


def test_negative_weights_are_discarded_before_renormalising() -> None:
    """UnityPy's compressed-weight decoder emits a fourth weight around -27 on
    a minority of vertices — 1.7% of the Captain, 6.3% of the Grot, none of the
    Riptide. One vertex weighted -29 drags itself 32 metres off the model.
    """
    weights, repaired = remap_weights(
        [(0, 1, 2, 3)], [(1.0, 0.2903, 0.2258, -29.0)], remap=[0, 1, 2, 3]
    )
    assert repaired == 1
    assert all(w >= 0.0 for w in weights.weights)
    assert sum(weights.weights) == pytest.approx(1.0)
    # The surviving three keep their ratios.
    assert weights.weights[0] / weights.weights[1] == pytest.approx(1.0 / 0.2903, rel=1e-6)


def test_weights_are_renormalised_even_when_valid() -> None:
    """Quantisation leaves sums a shade off one; a vertex summing to 0.98 sits
    2% of the way toward the origin, which reads as a whole-model shrink."""
    weights, repaired = remap_weights(
        [(0, 1, 0, 0)], [(0.5, 0.48, 0.0, 0.0)], remap=[0, 1]
    )
    assert repaired == 0
    assert sum(weights.weights) == pytest.approx(1.0)


def test_a_vertex_with_no_usable_weight_falls_back_to_one_bone() -> None:
    """Zero total would put the vertex at the origin, dragging a spike of
    geometry to the middle of the board."""
    weights, _ = remap_weights([(0, 0, 0, 0)], [(0.0, 0.0, 0.0, 0.0)], remap=[0])
    assert weights.weights[:INFLUENCES] == pytest.approx((1.0, 0.0, 0.0, 0.0))


def test_bone_indices_are_renumbered_into_skeleton_order() -> None:
    weights, _ = remap_weights([(2, 0, 0, 0)], [(1.0, 0.0, 0.0, 0.0)], remap=[5, 6, 7])
    assert weights.bones[0] == 7


def test_an_out_of_range_bone_index_does_not_crash() -> None:
    weights, _ = remap_weights([(99, 0, 0, 0)], [(1.0, 0.0, 0.0, 0.0)], remap=[0, 1])
    assert weights.bones[0] == 0


# --- posing -----------------------------------------------------------------


def test_a_channel_the_clip_omits_keeps_its_rest_value() -> None:
    """A clip that animates only rotation must not snap every bone's position
    to zero — which collapses the model into a point at the root."""
    from replay_fp.mecanim import BIND_ROTATION  # noqa: PLC0415

    skeleton, _ = _chain(0.0, 10.0)
    posed = pose_locals(skeleton, {skeleton.bones[1].path_hash: {BIND_ROTATION: (0, 0, 0, 1)}})
    assert posed[1][0] == pytest.approx(skeleton.bones[1].position)
    assert posed[0] == (
        skeleton.bones[0].position,
        skeleton.bones[0].rotation,
        skeleton.bones[0].scale,
    )


def test_deform_blends_by_weight() -> None:
    up = from_trs((0.0, 10.0, 0.0), NO_ROT, UNIT)
    matrices = [IDENTITY, up]
    assert deform((0.0, 0.0, 0.0), [(0, 0.5), (1, 0.5)], matrices) == pytest.approx(
        (0.0, 5.0, 0.0)
    )


def test_deform_ignores_out_of_range_bones() -> None:
    assert deform((1.0, 1.0, 1.0), [(9, 1.0)], [IDENTITY]) == pytest.approx((0.0, 0.0, 0.0))


def test_skin_matrices_are_identity_at_rest() -> None:
    skeleton, _ = _chain(0.0, 10.0, 5.0)
    corrected = derive_binds(skeleton)
    for m in skin_matrices(corrected, corrected.rest_globals()):
        assert m == pytest.approx(IDENTITY, abs=1e-9)


# --- re-seating onto bind poses ---------------------------------------------


def _bound(skeleton: Skeleton, offset: tuple[float, float, float]) -> list:
    """Bind poses consistent with a skeleton, as a renderer would ship them."""
    renderer = from_trs(offset, NO_ROT, UNIT)
    return [multiply(inverse(g), renderer) for g in skeleton.rest_globals()]


def test_a_bone_the_binds_disagree_with_is_moved_to_where_they_say() -> None:
    """The prefab is where the artist left the joint; the bind pose is where
    the game skins it from. On the Warboss those differ by 3.46 m."""
    skeleton, _ = _chain(0.0, 10.0, 10.0)
    shipped = _bound(skeleton, (0.0, 150.0, 0.0))
    # Pretend the authored scene has the tip 7 units from where its bind says.
    shipped[2] = multiply(shipped[2], from_trs((0.0, 7.0, 0.0), NO_ROT, UNIT))

    aligned, moved, worst = align_to_binds(skeleton, [0, 1, 2], shipped, 1e-6)
    assert (moved, round(worst, 6)) == (1, 7.0)
    assert bind_residual(aligned, [0, 1, 2], shipped) == pytest.approx(0.0, abs=1e-9)


def test_a_child_in_its_own_wrong_frame_is_placed_absolutely() -> None:
    """Correcting only the topmost outlier leaves nested groups wrong.

    The Warboss' right hand hangs off a shoulder, and the scene has BOTH in
    different frames from their binds — re-seating the shoulder and letting the
    hand ride along puts the hand somewhere neither says.
    """
    skeleton, _ = _chain(0.0, 10.0, 10.0)
    shipped = _bound(skeleton, (0.0, 150.0, 0.0))
    shipped[1] = multiply(shipped[1], from_trs((0.0, 4.0, 0.0), NO_ROT, UNIT))
    shipped[2] = multiply(shipped[2], from_trs((0.0, 9.0, 0.0), NO_ROT, UNIT))

    aligned, moved, _ = align_to_binds(skeleton, [0, 1, 2], shipped, 1e-6)
    assert moved == 2
    assert bind_residual(aligned, [0, 1, 2], shipped) == pytest.approx(0.0, abs=1e-9)


def test_a_frozen_bone_is_left_where_a_larger_rig_put_it() -> None:
    """Two renderers naming one bone should agree; the Warboss' body and gun
    disagree about his chest by 2.2 m, so the 91-bone list wins over the 8."""
    skeleton, _ = _chain(0.0, 10.0, 10.0)
    shipped = _bound(skeleton, (0.0, 150.0, 0.0))
    shipped[1] = multiply(shipped[1], from_trs((0.0, 4.0, 0.0), NO_ROT, UNIT))

    aligned, moved, _ = align_to_binds(skeleton, [0, 1, 2], shipped, 1e-6, frozen={1})
    assert moved == 0
    assert aligned.rest_globals()[1] == pytest.approx(skeleton.rest_globals()[1], abs=1e-9)


def test_an_agreeing_skeleton_is_returned_untouched() -> None:
    skeleton, _ = _chain(0.0, 10.0, 10.0)
    aligned, moved, worst = align_to_binds(
        skeleton, [0, 1, 2], _bound(skeleton, (0.0, 150.0, 0.0)), 1e-6
    )
    assert (moved, worst) == (0, 0.0)
    assert aligned == skeleton
