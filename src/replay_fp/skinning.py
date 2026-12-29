"""Skeletons, skin weights, and the checks that prove they line up.

Every intermediate here could be individually plausible and collectively wrong:
bone order, parent links, bind poses, the handedness conversion, the weight
layout. Two properties are asserted rather than each step:

* :func:`rest_error` — **skinning the mesh in its rest pose must reproduce the
  vertices the mesh already has.** This proves the weights and bone indices
  line up. It once proved far more, back when the shipped bind matrices were
  used as an input; since :func:`derive_binds`, ``global · bind`` is the
  identity at rest by construction and this test can no longer see a wrong
  hierarchy at all. Believing otherwise is what let a broken rig ship looking
  perfect in every still frame.
* :func:`bind_residual` — **the reconstructed hierarchy must agree with the
  bind poses Unity shipped.** That is the check that survives derived binds,
  and the one that catches a missing parent.

Two facts, both discovered the hard way and neither guessable:

* **Bind poses are relative to the renderer's transform, not the model root.**
  Walking ``m_Father`` and inverting disagrees with ``m_BindPose`` by exactly
  the renderer's own offset (150 cm on the Captain) — the same offset that puts
  a skinned mesh in its skeleton's space rather than the model's. So the
  shipped matrices are a constant off, which is why the *spread* is the signal
  and the value is not.
* **The skeleton has to make the same handedness trip as the mesh.** UnityPy
  negates X on vertices; bones that skip that are mirrored relative to the skin
  they drive, which animates smoothly and bends every joint the wrong way.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Container, Mapping, Sequence

from .transform3d import (
    IDENTITY,
    Mat4,
    from_trs,
    inverse,
    mirror_x_matrix,
    mirror_x_point,
    mirror_x_quat,
    multiply,
    normalise_quat,
    transform_point,
)

#: Unity skins with at most four influences per vertex, and so does Godot.
INFLUENCES = 4

#: How far a rest-pose vertex may land from where the mesh says it is, in
#: metres, before the reconstruction is considered broken. A tenth of a
#: millimetre — comfortably above float noise, far below anything visible.
REST_TOLERANCE_M = 1e-4


@dataclass(frozen=True)
class Bone:
    """One joint: where it rests, who it hangs from, how it unskins the mesh."""

    name: str
    parent: int
    position: tuple[float, float, float]
    rotation: tuple[float, float, float, float]
    scale: tuple[float, float, float]
    #: Inverse bind matrix, converted to the mesh's space.
    bind: Mat4
    #: The hash the clip bindings use to name this bone.
    path_hash: int
    #: A fixed transform applied between this bone's parent and itself.
    #:
    #: Only :func:`place` sets it, to carry the whole skeleton into the mesh's
    #: metre space without conjugating every bone. It is **not** a way to fold
    #: away missing hierarchy: an earlier version built one skeleton per
    #: renderer from its ``m_Bones`` and folded the gaps in here, on the
    #: assumption that a transform absent from a bone list is never animated.
    #: That assumption is false — Trajann's weapon renderer lists 45 bones
    #: while his clips animate 101 transforms, so 56 animated joints became
    #: static offsets and the sword hung 4.87 m from the hand that held it.
    #: See :func:`unitmesh.extract_hierarchy`.
    pre: Mat4 = IDENTITY


@dataclass(frozen=True)
class Skeleton:
    bones: tuple[Bone, ...]

    def __len__(self) -> int:
        return len(self.bones)

    @property
    def by_hash(self) -> dict[int, int]:
        return {bone.path_hash: index for index, bone in enumerate(self.bones)}

    def rest_globals(self) -> list[Mat4]:
        """Each bone's global transform in the rest pose."""
        return self.globals([(b.position, b.rotation, b.scale) for b in self.bones])

    def globals(self, locals_: Sequence[tuple]) -> list[Mat4]:
        """Compose a list of local TRS up the hierarchy.

        Bones are stored parents-first (:func:`_topological`), so one forward
        pass suffices and no bone is ever composed before its parent. Each
        bone's folded intermediates are applied between its parent and itself.
        """
        out: list[Mat4] = []
        for index, bone in enumerate(self.bones):
            position, rotation, scale = locals_[index]
            local = multiply(bone.pre, from_trs(position, rotation, scale))
            out.append(local if bone.parent < 0 else multiply(out[bone.parent], local))
        return out


@dataclass(frozen=True)
class SkinWeights:
    """Per-vertex influences, flattened. Four bones and four weights each."""

    bones: tuple[int, ...]
    weights: tuple[float, ...]

    @property
    def vertex_count(self) -> int:
        return len(self.bones) // INFLUENCES


def skin_matrices(skeleton: Skeleton, globals_: Sequence[Mat4]) -> list[Mat4]:
    """``global · bind`` per bone — what actually moves a vertex."""
    return [multiply(globals_[i], skeleton.bones[i].bind) for i in range(len(skeleton.bones))]


def deform(
    position: tuple[float, float, float],
    influences: Sequence[tuple[int, float]],
    matrices: Sequence[Mat4],
) -> tuple[float, float, float]:
    """Linear blend skinning for one vertex."""
    x = y = z = 0.0
    for bone, weight in influences:
        if weight == 0.0 or bone < 0 or bone >= len(matrices):
            continue
        px, py, pz = transform_point(matrices[bone], position)
        x += px * weight
        y += py * weight
        z += pz * weight
    return (x, y, z)


def rest_error(
    positions: Sequence[float],
    weights: SkinWeights,
    skeleton: Skeleton,
    *,
    sample: int = 400,
) -> float:
    """Largest distance between a rest-skinned vertex and the authored one.

    This is the acceptance test for the entire extraction. Sampled rather than
    exhaustive because 30,000 vertices times 88 bones is slow and a systematic
    error shows up in the first dozen.
    """
    matrices = skin_matrices(skeleton, skeleton.rest_globals())
    count = weights.vertex_count
    if count == 0:
        return 0.0
    step = max(count // sample, 1)
    worst = 0.0
    for vertex in range(0, count, step):
        base = vertex * INFLUENCES
        influences = [
            (weights.bones[base + i], weights.weights[base + i]) for i in range(INFLUENCES)
        ]
        original = (positions[vertex * 3], positions[vertex * 3 + 1], positions[vertex * 3 + 2])
        moved = deform(original, influences, matrices)
        worst = max(worst, max(abs(a - b) for a, b in zip(original, moved)))
    return worst


# --------------------------------------------------------------------------
# extraction
# --------------------------------------------------------------------------


def _topological(parents: Sequence[int]) -> list[int]:
    """Order bones so every parent precedes its children.

    Unity's ``m_Bones`` is in whatever order the exporter emitted, which is
    usually but not always parents-first. Composing a child before its parent
    yields a skeleton that is subtly wrong only for the bones that happened to
    be out of order — the worst kind of wrong.
    """
    order: list[int] = []
    placed = [False] * len(parents)

    def visit(index: int, depth: int = 0) -> None:
        if placed[index] or depth > len(parents):
            return
        parent = parents[index]
        if parent >= 0:
            visit(parent, depth + 1)
        if not placed[index]:
            placed[index] = True
            order.append(index)

    for index in range(len(parents)):
        visit(index)
    return order


def build_skeleton(
    bone_locals: Sequence[tuple[tuple, tuple, tuple]],
    parents: Sequence[int],
    binds: Sequence[Mat4],
    hashes: Sequence[int],
    names: Sequence[str],
    pres: Sequence[Mat4] | None = None,
) -> tuple[Skeleton, list[int]]:
    """Assemble a skeleton in mesh space. Returns it and the old->new remap.

    Inputs are still in Unity's space; the handedness conversion happens here,
    once, so no caller can apply it twice or forget it.
    """
    order = _topological(parents)
    remap = [0] * len(order)
    for new_index, old_index in enumerate(order):
        remap[old_index] = new_index

    bones: list[Bone] = []
    for old_index in order:
        position, rotation, scale = bone_locals[old_index]
        parent = parents[old_index]
        pre = pres[old_index] if pres is not None and old_index < len(pres) else IDENTITY
        bones.append(
            Bone(
                name=str(names[old_index]) if old_index < len(names) else f"bone_{old_index}",
                parent=remap[parent] if parent >= 0 else -1,
                position=mirror_x_point(position),
                rotation=normalise_quat(mirror_x_quat(rotation)),
                scale=(scale[0], scale[1], scale[2]),
                bind=mirror_x_matrix(binds[old_index]) if old_index < len(binds) else IDENTITY,
                path_hash=int(hashes[old_index]) if old_index < len(hashes) else 0,
                pre=mirror_x_matrix(pre),
            )
        )
    return Skeleton(tuple(bones)), remap


def align_to_binds(
    skeleton: Skeleton,
    indices: Sequence[int],
    shipped: Sequence[Mat4],
    tolerance: float,
    frozen: Container[int] = (),
) -> tuple[Skeleton, int, float]:
    """Seat every bone this renderer names onto the pose its bind pose implies.

    Returns the skeleton, how many bones moved, and the largest move.

    :func:`bind_residual` establishes that ``global_rest · bind`` is one
    constant ``R`` per renderer — that renderer's own transform. Where it comes
    out different, the authored scene has the bone somewhere its bind pose says
    it is not. On the Warboss' body this splits cleanly along anatomy: 45 bones
    agree, his left hand's 20 share a second frame, his right hand's 20 a
    third, and a shoulder and an elbow sit alone.

    **The bind poses win.** They are what Unity skins through, so they define
    where a joint is; the prefab transform is where the artist last left it.
    Each bound bone's global becomes ``R · bind⁻¹``.

    Corrections are applied parents-first and compose, through
    :attr:`Bone.pre`: a bone with no bind of its own (an intermediate, or a
    joint this renderer does not list) inherits whatever moved its parent, and
    a bone with one is placed absolutely and is unaffected by any correction
    above it. Only re-seating the topmost outlier is not enough — the Warboss'
    right hand hangs off his shoulder, and both are wrong by different amounts.

    ``frozen`` names bones a more authoritative renderer has already placed.
    They still take part in composing the hierarchy; they just do not move.
    """
    globals_ = skeleton.rest_globals()
    binds = {
        index: shipped[position]
        for position, index in enumerate(indices)
        if 0 <= index < len(globals_) and position < len(shipped)
    }
    if len(binds) < 2:
        return skeleton, 0, 0.0

    # The renderer's own transform: the residual the most bones agree on.
    # Grouped by rounding, not equality — these came through a matrix product,
    # and the groups are metres apart.
    groups: dict[tuple, int] = {}
    for index, bind in binds.items():
        key = tuple(round(v, 4) for v in multiply(globals_[index], bind))
        groups[key] = groups.get(key, 0) + 1
    reference = max(groups, key=lambda key: groups[key])

    bones = list(skeleton.bones)
    moved = 0
    worst = 0.0
    for index, bone in enumerate(bones):
        parent = IDENTITY if bone.parent < 0 else globals_[bone.parent]
        local = multiply(bone.pre, from_trs(bone.position, bone.rotation, bone.scale))
        current = multiply(parent, local)
        bind = None if index in frozen else binds.get(index)
        if bind is None:
            globals_[index] = current  # inherits its parent's correction
            continue
        try:
            desired = multiply(reference, inverse(bind))
            pre = multiply(multiply(inverse(parent), desired), inverse(local))
        except ValueError:
            globals_[index] = current
            continue
        globals_[index] = desired
        shift = max(abs(a - b) for a, b in zip(desired, current))
        if shift <= tolerance:
            continue
        moved += 1
        worst = max(worst, shift)
        bones[index] = Bone(
            name=bone.name,
            parent=bone.parent,
            position=bone.position,
            rotation=bone.rotation,
            scale=bone.scale,
            bind=bone.bind,
            path_hash=bone.path_hash,
            pre=multiply(pre, bone.pre),
        )
    return Skeleton(tuple(bones)), moved, worst


def derive_binds(skeleton: Skeleton) -> Skeleton:
    """Set every bind pose to ``inverse(global rest)``.

    Skinning then reads ``G(t) · G(rest)⁻¹`` — deformation relative to rest —
    which is exact at rest for any hierarchy and correct under animation for a
    *complete* one.

    That "for any hierarchy" is the catch, and it is why this function is
    deliberately not paired with a rest-pose assertion. Deriving the bind from
    the rest pose makes ``skin_matrices`` the identity at rest **by
    construction**, so :func:`rest_error` can no longer see a wrong skeleton;
    it only still proves the weights and bone indices line up. The check that
    the hierarchy is right is :func:`bind_residual`, against the matrices Unity
    shipped.
    """
    globals_ = skeleton.rest_globals()
    out: list[Bone] = []
    for index, bone in enumerate(skeleton.bones):
        try:
            bind = inverse(globals_[index])
        except ValueError:
            bind = bone.bind
        out.append(
            Bone(
                name=bone.name,
                parent=bone.parent,
                position=bone.position,
                rotation=bone.rotation,
                scale=bone.scale,
                bind=bind,
                path_hash=bone.path_hash,
                pre=bone.pre,
            )
        )
    return Skeleton(tuple(out))


def bind_residual(
    skeleton: Skeleton, indices: Sequence[int], shipped: Sequence[Mat4]
) -> float:
    """How much the reconstructed hierarchy disagrees with Unity's bind poses.

    Unity defines a bind pose as ``bone.worldToLocal · renderer.localToWorld``,
    so for the bones of ONE renderer ``global_rest · bind`` must come out the
    same rigid transform for every bone — that renderer's own rest transform.
    The returned spread is how far from constant it actually is.

    This is the only check on the reconstruction that survives
    :func:`derive_binds`, and it is a strong one: it fails if a parent link is
    wrong, if a transform is missing from the chain, if the handedness trip is
    applied unevenly, or if bone order and bind order have drifted apart. A
    rest-pose test sees none of those once the binds are derived.
    """
    globals_ = skeleton.rest_globals()
    residuals = [
        multiply(globals_[index], shipped[position])
        for position, index in enumerate(indices)
        if 0 <= index < len(globals_) and position < len(shipped)
    ]
    if len(residuals) < 2:
        return 0.0
    reference = residuals[0]
    return max(max(abs(a - b) for a, b in zip(row, reference)) for row in residuals)


def remap_weights(
    bone_indices: Sequence[Sequence[int]],
    bone_weights: Sequence[Sequence[float]],
    remap: Sequence[int],
) -> tuple[SkinWeights, int]:
    """Flatten per-vertex influences into skeleton order. Returns weights and
    the number of vertices that needed repairing.

    **Negative weights are discarded before renormalising.** UnityPy's
    compressed-weight decoder emits a fourth weight around −27 on a minority of
    vertices — 1.7% of the Captain, 6.3% of the Grot, none at all of the
    Riptide — where its running quantised sum overshoots the point at which the
    remainder is computed. A negative skin weight is not a thing: linear blend
    weights are a partition of unity. The surviving three carry the correct
    *ratios*, so clamping and renormalising recovers the intended influence
    rather than papering over it.

    Leaving them in is not an option worth considering: one vertex weighted
    −29 drags itself 32 metres off the model, which is what a mesh exploding
    across the map looks like.
    """
    flat_bones: list[int] = []
    flat_weights: list[float] = []
    repaired = 0
    for indices, weights in zip(bone_indices, bone_weights):
        picked = [
            (remap[int(b)] if 0 <= int(b) < len(remap) else 0, float(w))
            for b, w in zip(indices, weights)
        ][:INFLUENCES]
        while len(picked) < INFLUENCES:
            picked.append((0, 0.0))

        clean = [(b, w if w > 0.0 else 0.0) for b, w in picked]
        if clean != picked:
            repaired += 1

        # Renormalise regardless: quantisation leaves sums a shade off one, and
        # a vertex summing to 0.98 sits 2% of the way to the origin — a subtle
        # whole-model shrink that reads as a scale bug.
        total = sum(w for _, w in clean)
        if total > 0.0:
            clean = [(b, w / total) for b, w in clean]
        else:
            clean[0] = (clean[0][0], 1.0)

        for bone, weight in clean:
            flat_bones.append(bone)
            flat_weights.append(weight)
    return SkinWeights(tuple(flat_bones), tuple(flat_weights)), repaired


def place(skeleton: Skeleton, scale: float, offset: Sequence[float]) -> Skeleton:
    """Move a cm-space skeleton into the metre space the mesh was baked in.

    The mesh is scaled and grounded by :func:`unitmesh.ground`; the skeleton has
    to make the identical trip or the skin slides off the bones. Rather than
    conjugating every bone (which does not distribute cleanly over a transform
    with translation), the similarity ``S`` goes on the **root bones only** and
    its inverse on the bind poses:

        G'ᵢ = S·L₀·L₁···Lᵢ = (S·L₀)·L₁···Lᵢ      bind'ᵢ = bindᵢ·S⁻¹

    so ``G'·bind' = S·(G·bind)·S⁻¹`` and a vertex already in metres deforms
    exactly as its centimetre original did.
    """
    similarity = from_trs(tuple(offset), (0.0, 0.0, 0.0, 1.0), (scale, scale, scale))
    try:
        undo = inverse(similarity)
    except ValueError:
        return skeleton

    out: list[Bone] = []
    for bone in skeleton.bones:
        if bone.parent < 0:
            pre = multiply(similarity, bone.pre)
        else:
            pre = bone.pre
        out.append(
            Bone(
                name=bone.name,
                parent=bone.parent,
                position=bone.position,
                rotation=bone.rotation,
                scale=bone.scale,
                bind=multiply(bone.bind, undo),
                path_hash=bone.path_hash,
                pre=pre,
            )
        )
    return Skeleton(tuple(out))


def pose_locals(
    skeleton: Skeleton, sampled: Mapping[int, Mapping[int, Sequence[float]]]
) -> list[tuple]:
    """Turn a clip's sampled values into local TRS per bone.

    A bone the clip does not mention keeps its rest transform, and so does any
    channel the clip leaves out — a clip that animates only rotation must not
    snap every bone's position to zero.
    """
    from .mecanim import BIND_POSITION, BIND_ROTATION, BIND_SCALE  # noqa: PLC0415

    out: list[tuple] = []
    for bone in skeleton.bones:
        channels = sampled.get(bone.path_hash) or {}
        position = channels.get(BIND_POSITION)
        rotation = channels.get(BIND_ROTATION)
        scale = channels.get(BIND_SCALE)
        out.append(
            (
                mirror_x_point(position) if position else bone.position,
                normalise_quat(mirror_x_quat(rotation)) if rotation else bone.rotation,
                tuple(scale) if scale else bone.scale,
            )
        )
    return out
