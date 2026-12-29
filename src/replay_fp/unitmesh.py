"""Turn a unit's Unity asset bundle into renderable geometry.

Everything here that can be decided from text is a pure function over text, so
the traps below are tested without needing the (private, 68 GB) game build.
Only :func:`extract_unit` touches UnityPy.

Four things about this data are not obvious and each one renders visibly wrong
if you assume otherwise:

**The meshes are compressed.** ``m_MeshCompression = 2`` means the vertex
arrays read back as ``None``; ``m_IsReadable`` is ``False``. UnityPy's
``Mesh.export()`` decompresses to Wavefront OBJ anyway, and that is the only
path to the geometry.

**Vertices are in centimetres.** The prefab's transform carries
``localScale = 0.01``, which is the game converting authored centimetres to
world metres. That is where :data:`CM_TO_M` comes from — it is read off the
asset, not a guess, and :func:`extract_unit` reports the scale it actually saw.

**Parts do not share an origin.** These are skinned meshes: the vertices sit in
their skeleton's space, and the renderer's own transform holds the offset that
puts them back together. Trajann's body is authored 4.87 m below his spear.
Ignore it and the model comes apart. See :func:`ground`.

**Names are not a contract.** Most units name a mesh ``X_mesh`` and its
material ``X_mat``, but the shipped data contains misspellings
(``tyran_biovre`` for the Biovore, ``admec_marschall`` for the Marshall), a
pluralisation (Magnus' ``_weapons_mesh`` against ``_weapon_mat``) and
unit-wide materials that match no mesh at all. :func:`match_material` scores
instead of assuming.

What UnityPy's exporter already does, so we do not do it twice (read off
``UnityPy/export/MeshExporter.py``, not inferred):

* **Handedness is converted** — it negates X on positions and normals and
  reverses triangle winding to match. The result is right-handed and drops
  into Godot as-is. Note it negates X where a Unity→Godot conversion would
  negate Z; those differ by a 180° turn about Y, which is harmless while units
  carry no facing, and is the first thing to suspect when they do.
* **UVs are emitted raw**, in Unity's bottom-left-origin convention. Godot's
  origin is top-left, so V is flipped renderer-side in ``unit_models.gd``.
* **U legitimately exceeds 1.** These textures tile horizontally — up to 4x on
  the Reanimator — so the material must repeat rather than clamp. V staying
  inside [0,1] is the invariant worth checking; a U over 1 is not a bug.
"""

from __future__ import annotations

import re
import struct
import zlib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from . import mecanim

#: Authored centimetres to world metres — the prefab's own ``localScale``.
CM_TO_M = 0.01

#: Materials Unity supplies itself. They carry no unit art and their presence
#: on a renderer is meaningless (every skinned renderer here points at "Lit").
SHARED_MATERIALS = frozenset({"Lit", "Default-Material", "Sprites-Default"})

#: Texture slots that hold albedo, in preference order. The game ships two
#: shaders: mid-detail models use its own ``basecolorTex``, while the low LOD
#: (grots, horrors, infiltrators) uses stock Unity ``_MainTex``. Checking only
#: the first leaves every low-LOD unit untextured for no visible reason.
ALBEDO_SLOTS = ("basecolorTex", "_MainTex", "_BaseMap", "_AlbedoTex")

#: A mesh whose name contains one of these is something the unit *holds*.
#: Held things reach over the head and dip below the feet, so they must not
#: decide where the ground is or how tall the unit stands.
HELD_PART_TOKENS = ("weapon", "weapons")

#: Plausible standing height in metres. A Grot is ~1.2 m; Magnus is ~8 m. A
#: model outside this band means the scale assumption broke, and a silent 80 m
#: Space Marine is much harder to notice than a warning.
MIN_PLAUSIBLE_HEIGHT_M = 0.4
MAX_PLAUSIBLE_HEIGHT_M = 20.0

#: How far a part may sit outside the body's vertical span before it is treated
#: as living in a different space. Weapons legitimately reach above the head.
PART_COHERENCE_SLACK_M = 3.0

#: How far ``global_rest · shipped_bind`` may vary across one renderer's bones
#: before the reconstructed hierarchy is called wrong. See
#: :func:`skinning.bind_residual`.
#:
#: In authored centimetres, so this is a tenth of a millimetre — the residual
#: is a constant by construction and anything above float noise means a joint
#: is in the wrong place.
BIND_RESIDUAL_TOLERANCE = 0.01

_TOKEN_SPLIT = re.compile(r"[_\W]+")
#: Digit runs anywhere in a token, not only at the end. The variant number in
#: ``body02head03`` is embedded, and matching only the trailing run puts
#: ``body01head01`` and ``body02head01`` in different families — which renders
#: two Grots standing inside each other.
_DIGIT_RUN = re.compile(r"\d+")


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Geometry:
    """Triangles ready for a renderer. Flat tuples, renderer-agnostic."""

    positions: tuple[float, ...]  # 3 per vertex
    normals: tuple[float, ...]  # 3 per vertex
    uvs: tuple[float, ...]  # 2 per vertex
    indices: tuple[int, ...]  # 3 per triangle
    #: For each vertex here, which OBJ position it came from.
    #:
    #: Interning emits vertices in first-*use* order, so this is not the
    #: identity — vertex 0 is whichever position the first face happened to
    #: name. Skin weights are numbered by the mesh, so they can only be joined
    #: to this geometry through here. Assuming they are parallel silently puts
    #: every weight on the wrong vertex.
    source: tuple[int, ...] = ()

    @property
    def vertex_count(self) -> int:
        return len(self.positions) // 3

    @property
    def triangle_count(self) -> int:
        return len(self.indices) // 3

    def bounds(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """Axis-aligned min and max. Empty geometry reports a zero box."""
        if not self.positions:
            return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
        xs = self.positions[0::3]
        ys = self.positions[1::3]
        zs = self.positions[2::3]
        return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))

    def transformed(self, scale: float, offset: Sequence[float]) -> "Geometry":
        """Scale about the origin, then translate. Normals are unaffected."""
        ox, oy, oz = offset
        moved = []
        for i in range(0, len(self.positions), 3):
            moved.append(self.positions[i] * scale + ox)
            moved.append(self.positions[i + 1] * scale + oy)
            moved.append(self.positions[i + 2] * scale + oz)
        return Geometry(tuple(moved), self.normals, self.uvs, self.indices, self.source)


def parse_obj(text: str) -> Geometry:
    """Parse the Wavefront OBJ that ``Mesh.export()`` produces.

    OBJ indexes position, texcoord and normal separately, so one ``f`` corner
    is a *triple*. Renderers want one flat vertex buffer, so triples are
    interned — a vertex shared by two faces with the same triple is emitted
    once, and the same position split across a UV seam correctly becomes two.

    Faces with more than three corners are fanned. Negative (relative) indices
    are supported because the format allows them, even though Unity's export
    does not currently emit any.
    """
    positions: list[tuple[float, float, float]] = []
    texcoords: list[tuple[float, float]] = []
    normals: list[tuple[float, float, float]] = []

    out_positions: list[float] = []
    out_normals: list[float] = []
    out_uvs: list[float] = []
    out_indices: list[int] = []
    out_source: list[int] = []
    interned: dict[tuple[int, int, int], int] = {}

    def _resolve(raw: str, table: Sequence) -> int | None:
        if not raw:
            return None
        index = int(raw)
        if index > 0:
            index -= 1
        else:
            index += len(table)
        return index if 0 <= index < len(table) else None

    def _corner(chunk: str) -> int:
        bits = chunk.split("/")
        vi = _resolve(bits[0], positions)
        ti = _resolve(bits[1], texcoords) if len(bits) > 1 else None
        ni = _resolve(bits[2], normals) if len(bits) > 2 else None
        key = (-1 if vi is None else vi, -1 if ti is None else ti, -1 if ni is None else ni)
        existing = interned.get(key)
        if existing is not None:
            return existing

        index = len(out_positions) // 3
        px, py, pz = positions[vi] if vi is not None else (0.0, 0.0, 0.0)
        out_positions.extend((px, py, pz))
        nx, ny, nz = normals[ni] if ni is not None else (0.0, 1.0, 0.0)
        out_normals.extend((nx, ny, nz))
        u, v = texcoords[ti] if ti is not None else (0.0, 0.0)
        out_uvs.extend((u, v))
        out_source.append(vi if vi is not None else 0)
        interned[key] = index
        return index

    for line in text.splitlines():
        if not line or line[0] not in "vf":
            continue
        parts = line.split()
        if not parts:
            continue
        tag = parts[0]
        if tag == "v" and len(parts) >= 4:
            positions.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif tag == "vt" and len(parts) >= 3:
            texcoords.append((float(parts[1]), float(parts[2])))
        elif tag == "vn" and len(parts) >= 4:
            normals.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif tag == "f" and len(parts) >= 4:
            corners = [_corner(chunk) for chunk in parts[1:]]
            for i in range(1, len(corners) - 1):
                out_indices.extend((corners[0], corners[i], corners[i + 1]))

    return Geometry(
        tuple(out_positions),
        tuple(out_normals),
        tuple(out_uvs),
        tuple(out_indices),
        tuple(out_source),
    )


# --------------------------------------------------------------------------
# naming: which parts belong together, and which material dresses them
# --------------------------------------------------------------------------


def _tokens(name: str) -> list[str]:
    return [t for t in _TOKEN_SPLIT.split(name.lower()) if t]


def variant_family(mesh_name: str) -> tuple[str, tuple[int, ...]]:
    """Split a mesh name into its family and its variant numbers.

    A Grot bundle ships twelve meshes: two bodies, four heads for each, and two
    crates. They are alternatives, not pieces — render them all and the model
    grows four heads. Removing every digit run collapses ``body01head03`` and
    ``body02head01`` into one family ``orkss/grot/low/bodyhead/mesh``, whose
    members are ranked by their numbers so the choice is deterministic rather
    than dictionary order.
    """
    family: list[str] = []
    numbers: list[int] = []
    for token in _tokens(mesh_name):
        numbers.extend(int(run) for run in _DIGIT_RUN.findall(token))
        stem = _DIGIT_RUN.sub("", token)
        if stem:
            family.append(stem)
    return "/".join(family), tuple(numbers)


def select_parts(mesh_names: Iterable[str]) -> list[str]:
    """Keep one mesh per variant family — the lowest-numbered member.

    Order is by family name so the result never depends on bundle iteration
    order, which is what makes the baked output reproducible.
    """
    chosen: dict[str, tuple[tuple[int, ...], str]] = {}
    for name in mesh_names:
        family, numbers = variant_family(name)
        current = chosen.get(family)
        if current is None or (numbers, name) < current:
            chosen[family] = (numbers, name)
    return [name for _, (_, name) in sorted(chosen.items())]


def match_material(mesh_name: str, material_names: Iterable[str]) -> str | None:
    """Pick the material that dresses this mesh.

    Scored, not assumed, because the shipped names do not line up:
    ``tyran_biovre_01_mid_mesh`` must find ``tyran_biovore_01_mid_mat`` across a
    typo, and ``guild_magnus_01_mid_weapons_mesh`` must prefer ``_weapon_mat``
    over the body material despite the plural.

    Held-ness is scored first and on its own. It is the one signal that
    reliably separates a unit's materials, and shared tokens alone cannot see
    it: the Biovore's body and weapon materials share *equally many* tokens
    with a misspelt body mesh, so the alphabetical tie-break handed the body
    its weapon's skin. Agreeing on held-ness settles that before token overlap
    is consulted at all.

    Remaining ties go to shared tokens, then the longer common prefix, then the
    name — so the choice is stable whatever order the bundle iterates in.
    """
    candidates = [n for n in material_names if n not in SHARED_MATERIALS]
    return _best_material(mesh_name, candidates)


def albedo_texture(slots: Mapping[str, str]) -> str | None:
    """The base-colour texture out of a material's texture slots."""
    for slot in ALBEDO_SLOTS:
        name = slots.get(slot)
        if name:
            return name
    return None


def _best_material(mesh_name: str, candidates: Sequence[str]) -> str | None:
    if not candidates:
        return None

    mesh_tokens = set(_tokens(mesh_name)) - {"mesh"}
    mesh_held = is_held(mesh_name)
    best: tuple[int, int, int, str] | None = None
    winner: str | None = None
    for name in sorted(candidates):
        agrees = 1 if is_held(name) == mesh_held else 0
        overlap = len(mesh_tokens & (set(_tokens(name)) - {"mat"}))
        prefix = 0
        for a, b in zip(mesh_name, name):
            if a != b:
                break
            prefix += 1
        score = (agrees, overlap, prefix, name)
        if best is None or score > best:
            best, winner = score, name
    return winner


# --------------------------------------------------------------------------
# assembling a unit
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Part:
    """One drawable piece of a unit."""

    name: str
    geometry: Geometry
    texture: str | None = None
    #: Per-vertex bone influences, when this part is skinned. Indices address
    #: the unit's single skeleton (:attr:`UnitModel.skeleton`), not a per-part
    #: one — see :func:`extract_hierarchy` for why there is only one.
    skin: object | None = None


@dataclass(frozen=True)
class UnitModel:
    """A unit's whole model, in metres, standing on the origin."""

    slug: str
    parts: tuple[Part, ...]
    #: Standing height: feet to the top of the body, ignoring anything held.
    height: float
    #: Footprint half-width, from the body only.
    radius: float
    #: Topmost point of anything, weapons and banners included.
    extent_height: float = 0.0
    #: Parts dropped because they sat outside the body's space (see :func:`ground`).
    incoherent: tuple[str, ...] = ()
    #: Non-fatal observations worth surfacing in the extraction report.
    warnings: tuple[str, ...] = ()
    #: Mirror-symmetry of the body about X=0 and Z=0. The model faces along the
    #: less symmetric axis — see :func:`mirror_symmetry`.
    symmetry: tuple[float, float] = (0.0, 0.0)
    #: Decoded animation clips, keyed by their role (``idle`` / ``attack``).
    clips: tuple = ()
    #: The one skeleton every skinned part is bound to, placed in this model's
    #: metre space. ``None`` for a unit with no rig.
    skeleton: object | None = None

    @property
    def is_plausible(self) -> bool:
        return MIN_PLAUSIBLE_HEIGHT_M <= self.height <= MAX_PLAUSIBLE_HEIGHT_M

    @property
    def symmetry_gap(self) -> float:
        """How decisive the facing measurement is. See :data:`SYMMETRY_MARGIN`."""
        return self.symmetry[0] - self.symmetry[1]

    @property
    def facing_measured(self) -> bool:
        """True when the mesh is lopsided enough to name an axis at all."""
        return abs(self.symmetry_gap) >= SYMMETRY_MARGIN

    @property
    def forward_axis(self) -> str:
        """``"z"`` or ``"x"`` — measured where it can be, defaulted where not.

        A close call is not evidence for the minority answer, it is evidence of
        nothing: dynamic poses, capes and multi-limbed silhouettes are not
        symmetric about anything. Turning such a model 90° on a 0.05 difference
        would be a coin flip rendered as a fact, so below the margin this keeps
        the default that all 43 decisive models agree on.
        """
        if not self.facing_measured:
            return "z"
        return "z" if self.symmetry_gap > 0 else "x"


#: Bins per axis when measuring mirror symmetry. Enough to see a silhouette,
#: coarse enough that vertex density noise averages out.
_SYMMETRY_BINS = 24

#: How much clearer one axis must be before the measurement will name it.
#:
#: Read off the corpus, not chosen: across 59 baked models the gap
#: ``symX - symZ`` runs from -0.18 to +0.85 with a median of +0.37. Everything
#: above +0.2 is decisively X-symmetric (so, facing along Z); everything below
#: it — including all six models that lean the other way — sits in a noise band
#: populated by dynamic poses, capes and multi-limbed silhouettes that are
#: simply not symmetric about anything.
#:
#: **No model in the corpus is decisively X-facing.** So below this margin the
#: honest answer is "cannot tell", and the honest action is to keep the default
#: rather than turn a Chaos Lord sideways because his cloak billows left.
SYMMETRY_MARGIN = 0.2


def mirror_symmetry(geometry: Geometry) -> tuple[float, float]:
    """How mirror-symmetric the mesh is about X=0 and about Z=0, each in [0,1].

    Characters are built symmetric left-to-right and asymmetric front-to-back —
    a face and a backpack are not each other's reflection. So the axis a model
    *faces* along is the one with the LOWER score, and this measures which,
    rather than assuming it.

    Occupancy is compared in bins rather than matching vertices, because the
    two halves of a mesh are rarely vertex-identical even when the silhouette
    plainly mirrors.
    """
    if geometry.vertex_count == 0:
        return (0.0, 0.0)

    (min_x, min_y, min_z), (max_x, max_y, max_z) = geometry.bounds()
    height = max_y - min_y
    if height <= 0:
        return (0.0, 0.0)

    def score(axis: int, low: float, high: float) -> float:
        span = high - low
        if span <= 0:
            return 0.0
        centre = (low + high) / 2.0
        left = [0] * (_SYMMETRY_BINS * _SYMMETRY_BINS)
        right = [0] * (_SYMMETRY_BINS * _SYMMETRY_BINS)
        for i in range(0, len(geometry.positions), 3):
            offset = geometry.positions[i + axis] - centre
            level = (geometry.positions[i + 1] - min_y) / height
            row = min(int(level * _SYMMETRY_BINS), _SYMMETRY_BINS - 1)
            column = min(int(abs(offset) / (span / 2.0) * _SYMMETRY_BINS), _SYMMETRY_BINS - 1)
            (left if offset < 0 else right)[row * _SYMMETRY_BINS + column] += 1
        overlap = sum(min(a, b) for a, b in zip(left, right))
        total = sum(left) + sum(right)
        return (2.0 * overlap / total) if total else 0.0

    return (score(0, min_x, max_x), score(2, min_z, max_z))


def is_held(mesh_name: str) -> bool:
    """True for a mesh the unit carries rather than stands on."""
    tokens = set(_tokens(mesh_name))
    return any(token in tokens for token in HELD_PART_TOKENS)


@dataclass(frozen=True)
class _Grounded:
    parts: list[Part]
    height: float
    radius: float
    extent_height: float
    incoherent: list[str]
    #: Translation applied AFTER scaling, so a skeleton can make the same trip.
    centre: tuple[float, float, float] = (0.0, 0.0, 0.0)


def ground(
    parts: Sequence[tuple[str, Geometry, str | None, Sequence[float]]],
    *,
    scale: float = CM_TO_M,
) -> _Grounded:
    """Assemble parts into one model standing at the origin.

    Each entry is ``(name, geometry, texture, renderer_offset)`` where the
    offset is the renderer transform's local position, in the same authored
    units as the geometry.

    Two corrections, in order:

    1. **Rejoin the parts.** A skinned mesh's vertices are in its skeleton's
       space; the renderer transform holds where that space sits. Subtracting
       it puts every part back in one frame — without it Trajann's body sits
       4.87 m under his spear.
    2. **Stand it on the ground.** The model is then dropped so the *body's*
       lowest vertex is at y=0 and the body's footprint is centred on x=z=0,
       because a hex tile is a position on the floor, not a model origin.

    Held parts are excluded from that measurement deliberately. A Poxwalker's
    cleaver hangs 24 cm below his boots; ground on the combined box and the
    whole model floats. Sizes reported (:attr:`UnitModel.height`,
    ``radius``) come from the body for the same reason — a raised spear is not
    how tall someone is.

    A part still far outside the body's vertical span after step 1 is in a
    space we did not reconstruct. It is dropped and named, rather than left to
    float somewhere across the map.
    """
    if not parts:
        return _Grounded([], 0.0, 0.0, 0.0, [], (0.0, 0.0, 0.0))

    rejoined: list[tuple[str, Geometry, str | None]] = []
    for name, geometry, texture, offset in parts:
        ox, oy, oz = (float(v) for v in offset)
        shifted = geometry.transformed(scale, (-ox * scale, -oy * scale, -oz * scale))
        rejoined.append((name, shifted, texture))

    standing = [item for item in rejoined if not is_held(item[0])] or rejoined

    # The largest standing part is the body; it defines the space parts join.
    body = max(standing, key=lambda item: item[1].vertex_count)
    (_, body_low, _), (_, body_high, _) = body[1].bounds()

    kept: list[tuple[str, Geometry, str | None]] = []
    incoherent: list[str] = []
    for name, geometry, texture in rejoined:
        (_, low, _), (_, high, _) = geometry.bounds()
        if low > body_high + PART_COHERENCE_SLACK_M or high < body_low - PART_COHERENCE_SLACK_M:
            incoherent.append(name)
            continue
        kept.append((name, geometry, texture))

    if not kept:  # every part disagreed with the body: keep the body alone
        kept, incoherent = [body], [n for n, _, _ in rejoined if n != body[0]]

    kept_names = {name for name, _, _ in kept}
    floor = [item for item in standing if item[0] in kept_names] or kept
    low_corner, high_corner = _combined_bounds(floor)
    centre = (
        -(low_corner[0] + high_corner[0]) / 2.0,
        -low_corner[1],
        -(low_corner[2] + high_corner[2]) / 2.0,
    )
    final = [Part(name, geo.transformed(1.0, centre), tex) for name, geo, tex in kept]

    all_high = _combined_bounds([(p.name, p.geometry, p.texture) for p in final])[1]
    return _Grounded(
        parts=final,
        height=high_corner[1] - low_corner[1],
        radius=max(
            high_corner[0] - low_corner[0], high_corner[2] - low_corner[2]
        )
        / 2.0,
        extent_height=all_high[1],
        incoherent=sorted(incoherent),
        centre=centre,
    )


def _combined_bounds(
    items: Sequence[tuple[str, Geometry, str | None]],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    lows = [geometry.bounds()[0] for _, geometry, _ in items]
    highs = [geometry.bounds()[1] for _, geometry, _ in items]
    return (
        tuple(min(v[i] for v in lows) for i in range(3)),  # type: ignore[return-value]
        tuple(max(v[i] for v in highs) for i in range(3)),  # type: ignore[return-value]
    )


# --------------------------------------------------------------------------
# binary bake
# --------------------------------------------------------------------------

#: Sections per part, in order. The index JSON carries the counts; this file
#: carries only numbers, so the reader never parses and never guesses.
MESH_MAGIC = b"TRFPMESH"
MESH_FORMAT_VERSION = 1


#: Per-bone floats in a baked animation frame: position 3, rotation 4, scale 3.
POSE_STRIDE = 10


def pack_animation(frames: Sequence[Sequence[tuple]]) -> bytes:
    """Flatten sampled poses to float32: frame-major, then bone, then TRS.

    Every bone is written every frame, including the two thirds that never
    move. Storing only the animated ones would be about a third the size and
    needs a per-clip bone list the renderer must then indirect through — for a
    library that is already mostly texture, the simpler buffer is the better
    trade.
    """
    out = bytearray()
    for frame in frames:
        flat: list[float] = []
        for position, rotation, scale in frame:
            flat.extend(position)
            flat.extend(rotation)
            flat.extend(scale)
        out += struct.pack(f"<{len(flat)}f", *flat)
    return bytes(out)


def fold_pre(bone, position, rotation, scale) -> tuple[tuple, tuple, tuple]:
    """Compose a bone's intermediates into its local TRS.

    A renderer bone pose is three channels, not a matrix, so the folded
    transforms (see :attr:`skinning.Bone.pre`) cannot be handed over
    separately — they have to become part of the TRS the renderer sets. Bones
    with no intermediates skip the round trip entirely, which is almost all of
    them.
    """
    from .transform3d import IDENTITY, decompose, from_trs, multiply  # noqa: PLC0415

    if bone.pre == IDENTITY:
        return position, rotation, scale
    return decompose(multiply(bone.pre, from_trs(position, rotation, scale)))


def skeleton_shear(skeleton) -> float:
    """Worst TRS round-trip error over the skeleton's folded rest poses.

    Composition of transforms with non-uniform scale can produce shear, which
    three channels cannot represent — a sheared bone renders as a subtly wrong
    one and the wrongness compounds down the chain. Measured rather than
    assumed.
    """
    from .transform3d import IDENTITY, from_trs, multiply, recompose_error  # noqa: PLC0415

    worst = 0.0
    for bone in skeleton.bones:
        if bone.pre == IDENTITY:
            continue
        composed = multiply(bone.pre, from_trs(bone.position, bone.rotation, bone.scale))
        worst = max(worst, recompose_error(composed))
    return worst


def pack_skeleton(skeleton) -> list[dict]:
    """The skeleton as JSON: hierarchy, rest pose and bind matrices.

    Small enough to sit in the index (a hundred bones is a few hundred
    numbers), and having it there means the renderer can build the whole
    Skeleton3D before touching a binary.
    """
    out = []
    for bone in skeleton.bones:
        position, rotation, scale = fold_pre(bone, bone.position, bone.rotation, bone.scale)
        out.append(
            {
                "name": bone.name,
                "parent": bone.parent,
                "rest": [round(v, 6) for v in (*position, *rotation, *scale)],
                "bind": [round(v, 6) for v in bone.bind],
            }
        )
    return out


def pack_parts(parts: Sequence[Part]) -> bytes:
    """Serialise parts to the flat little-endian buffer the renderer reads.

    Per part, in order: positions (3 float32 per vertex), normals (3), UVs (2),
    then indices (int32). Sequential, no padding, no per-part header — the
    index JSON states every count, so the reader is a straight line of
    ``get_buffer(n)`` calls with nothing to misinterpret.
    """
    out = bytearray(MESH_MAGIC)
    out += struct.pack("<I", MESH_FORMAT_VERSION)
    for part in parts:
        geometry = part.geometry
        out += struct.pack(f"<{len(geometry.positions)}f", *geometry.positions)
        out += struct.pack(f"<{len(geometry.normals)}f", *geometry.normals)
        out += struct.pack(f"<{len(geometry.uvs)}f", *geometry.uvs)
        out += struct.pack(f"<{len(geometry.indices)}i", *geometry.indices)
        # Skin data trails the part it belongs to, so an unskinned part costs
        # nothing and the reader walks the same sequence either way.
        skin = getattr(part, "skin", None)
        if skin is not None:
            out += struct.pack(f"<{len(skin.bones)}i", *skin.bones)
            out += struct.pack(f"<{len(skin.weights)}f", *skin.weights)
    return bytes(out)


def unpack_parts(blob: bytes, layout: Sequence[Mapping]) -> list[Geometry]:
    """Inverse of :func:`pack_parts` — exercised by tests, not by the renderer."""
    if not blob.startswith(MESH_MAGIC):
        raise ValueError("not a replay-fp mesh buffer")
    cursor = len(MESH_MAGIC) + 4
    out: list[Geometry] = []
    for entry in layout:
        vertices = int(entry["vertex_count"])
        indices = int(entry["index_count"])

        def take(count: int, code: str, size: int) -> tuple:
            nonlocal cursor
            values = struct.unpack_from(f"<{count}{code}", blob, cursor)
            cursor += count * size
            return values

        positions = take(vertices * 3, "f", 4)
        normals = take(vertices * 3, "f", 4)
        uvs = take(vertices * 2, "f", 4)
        tri = take(indices, "i", 4)
        out.append(Geometry(positions, normals, uvs, tri))
    return out


def _uv_bounds(geometry: Geometry) -> list[float]:
    """``[u_min, v_min, u_max, v_max]`` — empty geometry reports a zero box."""
    if not geometry.uvs:
        return [0.0, 0.0, 0.0, 0.0]
    us, vs = geometry.uvs[0::2], geometry.uvs[1::2]
    return [
        round(min(us), 5),
        round(min(vs), 5),
        round(max(us), 5),
        round(max(vs), 5),
    ]


def model_index_entry(model: UnitModel, *, mesh_file: str) -> dict:
    """The JSON the renderer reads to walk :func:`pack_parts`' buffer."""
    return {
        "file": mesh_file,
        "height": round(model.height, 4),
        "extent_height": round(model.extent_height, 4),
        "radius": round(model.radius, 4),
        "forward_axis": model.forward_axis,
        "facing_measured": model.facing_measured,
        "symmetry": [round(v, 4) for v in model.symmetry],
        "parts": [
            {
                "name": part.name,
                "vertex_count": part.geometry.vertex_count,
                "index_count": len(part.geometry.indices),
                "texture": part.texture,
                "skinned": part.skin is not None,
                # Recorded so the renderer's UV channel can be checked against
                # the source rather than against a guessed range. "V stays in
                # [0,1]" looked like a safe invariant and holds for 116 of 118
                # parts — the Autarch's blade and the Killa Kan's saw tile
                # vertically too, so it would have failed them for being real.
                "uv_bounds": _uv_bounds(part.geometry),
            }
            for part in model.parts
        ],
        "incoherent_parts": list(model.incoherent),
        "warnings": list(model.warnings),
    }


# --------------------------------------------------------------------------
# the one impure function
# --------------------------------------------------------------------------


def extract_unit(bundle_file: str | Path, slug: str, texture_dir: str | Path | None = None):
    """Read one unit bundle into a :class:`UnitModel`, writing its textures.

    Returns ``None`` when the bundle holds no mesh at all, which is a real case
    — some ``units/`` entries are effects or podiums, not combatants.
    """
    import UnityPy  # noqa: PLC0415  — optional dependency, extraction only

    UnityPy.config.FALLBACK_UNITY_VERSION = "6000.3.13f1"
    env = UnityPy.load(str(bundle_file))
    objects = {obj.path_id: obj for obj in env.objects}

    materials: dict[str, dict[str, str]] = {}
    textures: dict[str, object] = {}
    for obj in env.objects:
        if obj.type.name == "Texture2D":
            data = obj.read()
            textures.setdefault(str(data.m_Name), data)
        elif obj.type.name == "Material":
            tree = obj.read_typetree()
            name = str(tree.get("m_Name") or "")
            slots: dict[str, str] = {}
            for entry in (tree.get("m_SavedProperties") or {}).get("m_TexEnvs") or []:
                if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                    continue
                target = objects.get(((entry[1] or {}).get("m_Texture") or {}).get("m_PathID"))
                if target is not None and target.type.name == "Texture2D":
                    slots[str(entry[0])] = str(target.read().m_Name)
            if name:
                materials[name] = slots

    warnings: list[str] = []
    raw: dict[str, tuple[Geometry, tuple[float, float, float]]] = {}
    weights_by_part: dict[str, object] = {}
    sources: dict[str, object] = {}
    rigs: dict[str, tuple] = {}
    clips: dict[str, object] = {}

    built = extract_hierarchy(objects)
    skeleton, bone_of = built if built is not None else (None, {})
    for obj in env.objects:
        if obj.type.name != "AnimationClip":
            continue
        try:
            decoded = mecanim.decode_clip(obj.read_typetree())
        except Exception as exc:  # noqa: BLE001 — one bad clip must not lose the unit
            warnings.append(f"clip: {type(exc).__name__}: {exc}")
            continue
        role = clip_role(decoded.name)
        # First clip of a role wins: units ship low- and mid-detail variants of
        # the same animation, and they are the same motion.
        if role and decoded.duration > 0 and role not in clips:
            clips[role] = decoded
    for obj in env.objects:
        if obj.type.name not in ("SkinnedMeshRenderer", "MeshRenderer", "MeshFilter"):
            continue
        tree = obj.read_typetree()
        mesh_ref = tree.get("m_Mesh")
        target = objects.get((mesh_ref or {}).get("m_PathID")) if mesh_ref else None
        if target is None or target.type.name != "Mesh":
            continue
        mesh = target.read()
        name = str(mesh.m_Name)
        if name in raw:
            continue
        try:
            geometry = parse_obj(mesh.export())
        except Exception as exc:  # noqa: BLE001 — one bad mesh must not lose the unit
            warnings.append(f"mesh {name}: {type(exc).__name__}: {exc}")
            continue
        if not geometry.indices:
            continue
        raw[name] = (geometry, _renderer_offset(tree, objects))
        if skeleton is not None and obj.type.name == "SkinnedMeshRenderer":
            rig = _extract_rig(tree, mesh, bone_of, warnings, name)
            if rig is not None:
                weights_by_part[name] = rig[0]
                sources[name] = geometry.source
                rigs[name] = rig[1:]

    if not raw:
        return None

    keep = select_parts(raw)
    dropped = sorted(set(raw) - set(keep))
    if dropped:
        warnings.append(f"variant alternatives not rendered: {', '.join(dropped)}")

    assembled: list[tuple[str, Geometry, str | None, tuple[float, float, float]]] = []
    wanted: set[str] = set()
    for name in keep:
        geometry, offset = raw[name]
        material = match_material(name, materials)
        texture = albedo_texture(materials.get(material or "") or {})
        if material and texture is None:
            warnings.append(f"material {material} has no albedo texture")
        if texture:
            wanted.add(texture)
        assembled.append((name, geometry, texture, offset))

    if texture_dir is not None:
        directory = Path(texture_dir)
        directory.mkdir(parents=True, exist_ok=True)
        for texture_name in sorted(wanted):
            data = textures.get(texture_name)
            if data is None:
                warnings.append(f"texture {texture_name} not in bundle")
                continue
            try:
                data.image.save(directory / f"{texture_name}.png")
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"texture {texture_name}: {type(exc).__name__}: {exc}")

    grounded = ground(assembled)
    if grounded.incoherent:
        warnings.append(f"parts dropped as out-of-space: {', '.join(grounded.incoherent)}")
    skeleton = _align_hierarchy(skeleton, rigs, warnings)
    grounded, placed = _attach_rig(grounded, skeleton, weights_by_part, sources)
    if placed is not None and grounded.extent_height > 0:
        used = {b for part in grounded.parts if part.skin is not None for b in part.skin.bones}
        ratio = skeleton_extent(placed, used) / grounded.extent_height
        if not SKELETON_SCALE_BAND[0] <= ratio <= SKELETON_SCALE_BAND[1]:
            warnings.append(
                f"skeleton is {ratio:.3g}x the model's size — bones and mesh are in "
                "different spaces, and animation will throw the mesh across the board"
            )

    body = max(
        (p for p in grounded.parts if not is_held(p.name)),
        key=lambda p: p.geometry.vertex_count,
        default=None,
    )
    symmetry = mirror_symmetry(body.geometry) if body is not None else (0.0, 0.0)

    model = UnitModel(
        slug=slug,
        parts=tuple(grounded.parts),
        height=grounded.height,
        radius=grounded.radius,
        extent_height=grounded.extent_height,
        incoherent=tuple(grounded.incoherent),
        warnings=tuple(warnings),
        symmetry=symmetry,
        clips=tuple(sorted(clips.items())),
        skeleton=placed,
    )
    if model.forward_axis != "z":
        warnings.append(
            f"measurably faces along {model.forward_axis} "
            f"(symmetry {symmetry[0]:.2f}/{symmetry[1]:.2f}) — will render turned 90 degrees"
        )
        model = replace(model, warnings=tuple(warnings))
    return model


def extract_hierarchy(objects: Mapping):
    """Build ONE skeleton per unit, from the whole transform hierarchy.

    Returns ``(skeleton, {transform path id: bone index})``, or ``None`` when
    the bundle holds no usable rig.

    **Every transform under the model root becomes a bone**, whether or not any
    renderer lists it. That is the correction for the defect this function
    replaces. The old code built one skeleton per SkinnedMeshRenderer out of
    its ``m_Bones``, and folded whatever sat in the gaps into a static offset,
    on the stated assumption that a transform absent from a bone list is never
    animated.

    Measured against the shipped clips, that assumption is false everywhere:

    ========================  =====  ========  =================
    unit / renderer           bones  animated  missing from list
    ========================  =====  ========  =================
    trajann body                 98       101                  3
    trajann weapon               45       101                 56
    calgar weapon                41        88                 47
    warboss weapon                8       289                281
    ========================  =====  ========  =================

    Every missing joint froze at its rest pose while the body swung through it,
    so a weapon drifted metres from the hand holding it — and each part drifted
    *differently*, because each skipped a different set. Two parts of one unit
    disagreed about where a shared bone was on 65 of 87 baked clips.

    A single hierarchy has no gaps to fold, so nothing is assumed about what is
    animated: every transform is present and any binding can reach it. The
    bones are also in one space, which is what makes a weapon stay in a hand.

    The root's own transform is excluded, exactly as Unity's bone-path hashes
    exclude it. Bone space is therefore root-local — the centimetres the mesh
    is authored in — and :func:`skinning.place` makes the same trip to metres
    that :func:`ground` makes with the vertices.
    """
    from .skinning import build_skeleton  # noqa: PLC0415

    transforms = {
        path_id: obj.read_typetree()
        for path_id, obj in objects.items()
        if getattr(obj, "type", None) is not None and obj.type.name == "Transform"
    }
    if not transforms:
        return None

    def father(path_id: int):
        return (transforms[path_id].get("m_Father") or {}).get("m_PathID")

    roots = [p for p in transforms if father(p) not in transforms]
    if len(roots) != 1:
        # Several disconnected trees means this is not one model, and guessing
        # which is the unit would be a coin flip rendered as a fact.
        return None
    root = roots[0]

    def name_of(path_id: int) -> str:
        owner = objects.get((transforms[path_id].get("m_GameObject") or {}).get("m_PathID"))
        return str(owner.read_typetree().get("m_Name") or "") if owner else ""

    ordered = [p for p in transforms if p != root]
    index_of = {path_id: i for i, path_id in enumerate(ordered)}
    locals_ = [_local_trs(transforms[p]) for p in ordered]
    parents = [index_of.get(father(p), -1) for p in ordered]
    names = [name_of(p) or f"bone_{i}" for i, p in enumerate(ordered)]
    hashes = [_path_hash(p, transforms, name_of) for p in ordered]

    skeleton, remap = build_skeleton(locals_, parents, [], hashes, names)
    return skeleton, {path_id: remap[i] for path_id, i in index_of.items()}


def _path_hash(path_id: int, transforms: Mapping, name_of) -> int:
    """The CRC32 of a transform's path — how a clip binding names a bone.

    Verified against ``m_BoneNameHashes``: 88 of 88 on the Captain. Computing
    it here rather than reading that array is what lets an intermediate
    transform — one no renderer lists, and so one with no shipped hash — still
    be found by the clip that animates it.
    """
    parts: list[str] = []
    current = path_id
    for _ in range(64):  # a scene graph cannot cycle, but do not hang if it does
        parent = (transforms[current].get("m_Father") or {}).get("m_PathID")
        if parent not in transforms:  # `current` is the root: not part of the path
            break
        parts.append(name_of(current))
        current = parent
    return zlib.crc32("/".join(reversed(parts)).encode("utf-8")) & 0xFFFFFFFF


#: How a clip's name maps to the role the renderer asks for. Checked in order,
#: so `attack` wins over `idle` in a name that somehow contains both.
CLIP_ROLES = (("attack", "attack"), ("idle", "idle"), ("death", "death"), ("cheer", "cheer"))

#: Sampling rate for baked animation. The clips are authored at 30 Hz; sampling
#: faster invents nothing and sampling slower loses the snap of an attack.
ANIMATION_FPS = 30.0


def clip_role(name: str) -> str | None:
    """The role a clip name announces, or ``None`` for one we do not use.

    Every unit also ships a clip called ``Recorded`` — a timeline asset that
    animates nothing on these rigs (verified: zero moving bones) — so matching
    on role rather than taking whatever is present keeps it out.
    """
    lowered = name.lower()
    for token, role in CLIP_ROLES:
        if token in lowered:
            return role
    return None


def sample_clip(clip, skeleton, fps: float = ANIMATION_FPS) -> list[list[tuple]]:
    """Sample a decoded clip into per-frame local poses for one skeleton.

    Sampled rather than keyframed on purpose: the renderer then does one array
    lookup and a lerp, with no curve evaluation and no per-bone key search.
    """
    from .skinning import pose_locals  # noqa: PLC0415

    frames = max(int(round(clip.duration * fps)), 1)
    out: list[list[tuple]] = []
    for frame in range(frames + 1):  # inclusive, so a loop closes on itself
        t = min(frame / fps, clip.duration)
        posed = pose_locals(skeleton, clip.pose(t))
        out.append(
            [
                fold_pre(bone, *posed[i])
                for i, bone in enumerate(skeleton.bones)
            ]
        )
    return out


def _align_hierarchy(skeleton, rigs: Mapping, warnings: list[str]):
    """Reconcile the reconstructed rest pose with every renderer's bind poses.

    Runs once per renderer, each placing only the bones *it* names — a weapon
    renderer knows where its weapon bones belong and says nothing about the
    legs. Two renderers that both list a bone should want it in the same place,
    since both describe the same rig; the Warboss is the case where they do
    not, disagreeing about his chest by 2.2 m.

    **Biggest rig first, and a bone is placed once.** The body renderer names
    91 bones and the gun names 8, so the body is describing the skeleton and
    the gun is describing a fragment of it. Letting the fragment overwrite the
    chest because its name sorts later would be arbitrary. The contradiction is
    reported either way.

    The measurement worth keeping is how far the authored scene had drifted
    from its own bind poses, so the residual is taken *before* correcting.
    Afterwards it is zero by construction and says nothing.
    """
    from .skinning import align_to_binds, bind_residual  # noqa: PLC0415

    if skeleton is None:
        return skeleton
    drift = max(
        (bind_residual(skeleton, remap, shipped) for remap, shipped in rigs.values() if shipped),
        default=0.0,
    )
    seated: set[int] = set()
    for name in sorted(rigs, key=lambda key: (-len(rigs[key][0]), key)):
        remap, shipped = rigs[name]
        if not shipped:
            continue
        skeleton, _, worst = align_to_binds(
            skeleton, remap, shipped, BIND_RESIDUAL_TOLERANCE, frozen=seated
        )
        contested = seated.intersection(index for index in remap if index >= 0)
        if contested and worst > BIND_RESIDUAL_TOLERANCE:
            warnings.append(
                f"{name}: disagrees with a larger rig about {len(contested)} shared bones; "
                "kept the larger rig's placement"
            )
        seated.update(index for index in remap if index >= 0)
    if drift > BIND_RESIDUAL_TOLERANCE:
        warnings.append(
            f"authored rest pose was {drift:.3f} off its own bind poses; "
            "re-seated onto the bind poses"
        )
    return skeleton


def skeleton_extent(skeleton, used: Iterable[int] | None = None) -> float:
    """The size of the box the bones sit in, in metres. Largest axis.

    Paired with the model's own height in :func:`extract_unit`, this is the
    check that a skeleton is in the same *scale* as the mesh it drives — the
    one thing neither the rest pose nor the bind residual can see.

    Both are blind to it for the same reason: they are relative. Deriving the
    bind from the rest pose makes ``global · bind`` the identity at rest at any
    size, and the bind residual compares bones to each other. A skeleton a
    hundredth of the right size passes both and then throws the mesh across the
    board on the first animated frame, because every joint pivots a hundred
    times too close to the origin.

    ``used`` restricts the measurement to bones some vertex is weighted to,
    which is the set whose pivots matter. It also has to be restricted, because
    a renderer's own transform is a transform and therefore a bone, and it is
    authored somewhere arbitrary — Trajann's is 487 units from his rig. Nothing
    is skinned to it and Unity ignores it, but left in the measurement it reads
    as a skeleton 131x too big.
    """
    globals_ = skeleton.rest_globals()
    indices = range(len(globals_)) if used is None else sorted(set(used))
    positions = [
        (globals_[i][3], globals_[i][7], globals_[i][11])
        for i in indices
        if 0 <= i < len(globals_)
    ]
    if not positions:
        return 0.0
    return max(
        max(p[axis] for p in positions) - min(p[axis] for p in positions) for axis in range(3)
    )


#: How far a skeleton's size may stray from its model's height before the two
#: are considered to be in different spaces.
#:
#: Loose deliberately: a bone cloud is not a silhouette. It stops short of the
#: skin, so it measures smaller than the model, and a unit with a long weapon
#: bone chain can measure larger. Across the corpus the ratio runs from about
#: 0.5 to 1.6 when everything is right — and the failure this exists for was a
#: factor of a hundred, not a factor of two.
SKELETON_SCALE_BAND = (0.2, 5.0)


def _attach_rig(grounded, skeleton, weights_by_part: Mapping, sources: Mapping):
    """Place the unit's one skeleton, and reorder each part's weights onto it.

    :func:`ground` scales the vertices by :data:`CM_TO_M` and then translates
    them to stand the model up. The skeleton has to make the identical trip; a
    skeleton left in centimetres drives a metre-sized mesh, which is a model
    that explodes on the first frame of animation.

    It makes that trip **once**, because there is one skeleton. The renderer
    offsets that :func:`ground` subtracts per part do not appear here: bones
    are in root-local space already, and shifting a shared skeleton by one
    part's offset is what used to put Trajann's sword in a different frame from
    the hand holding it.

    **The trip is a translation only — the scale is already in the bones.**
    Both halves of a unit hang off the model root: the renderers, and a bone
    node (``Root_M``) that is the top of the skeleton. Each carries
    ``localScale = 0.01``. So the vertices need :data:`CM_TO_M` applied by hand
    because :func:`ground` reads them out of the renderer's own space, while
    the bones already passed through theirs.

    Scaling them a second time here made the skeleton a hundredth the size of
    the mesh it drives. Nothing looked wrong at rest — bind poses are derived
    from that same skeleton, so the rest pose is exact however small it is —
    but every joint then pivoted a hundred times too close to the origin, and
    the first frame of animation threw limbs eight metres across the board.
    :func:`skeleton_extent` is the check for it.
    """
    from .skinning import SkinWeights, derive_binds, place  # noqa: PLC0415

    if skeleton is None or not weights_by_part:
        return grounded, None

    placed = derive_binds(place(skeleton, 1.0, grounded.centre))

    parts: list[Part] = []
    for part in grounded.parts:
        weights = weights_by_part.get(part.name)
        if weights is None:
            parts.append(part)
            continue
        bones: list[int] = []
        blend: list[float] = []
        for vertex in sources.get(part.name) or range(weights.vertex_count):
            base = int(vertex) * 4
            if base + 4 <= len(weights.bones):
                bones.extend(weights.bones[base : base + 4])
                blend.extend(weights.weights[base : base + 4])
            else:
                bones.extend((0, 0, 0, 0))
                blend.extend((1.0, 0.0, 0.0, 0.0))
        parts.append(replace(part, skin=SkinWeights(tuple(bones), tuple(blend))))
    return replace(grounded, parts=parts), placed


def _extract_rig(tree, mesh, bone_of, warnings: list[str], name: str):
    """One renderer's rig data, indexed into the unit's skeleton.

    Returns ``(weights, bone remap, shipped bind poses)``, or ``None``.

    A renderer's ``m_Bones`` is its own private numbering of a subset of the
    hierarchy; the weights arrive in that numbering and are remapped into the
    unit skeleton's here. Everything else about the rig — parents, rest poses,
    which joints exist — now comes from :func:`extract_hierarchy` and not from
    this list, which is the whole point: the list is incomplete.

    The weights come from ``MeshHandler``, which numbers vertices the way the
    *mesh* does. The OBJ export interns by ``(v/vt/vn)`` triple and emits in
    first-use order, so its vertex k is some other mesh vertex — the two lists
    have to be joined through :attr:`Geometry.source`, not assumed parallel.
    Assuming it puts every weight on the wrong vertex, which looks like a rig
    that is subtly, unfixably wrong.
    """
    from UnityPy.helpers.MeshHelper import MeshHandler  # noqa: PLC0415

    from .skinning import remap_weights  # noqa: PLC0415
    from .transform3d import mirror_x_matrix  # noqa: PLC0415

    bones = tree.get("m_Bones") or []
    if not bones:
        return None
    remap = [bone_of.get((b or {}).get("m_PathID"), -1) for b in bones]
    if any(index < 0 for index in remap):
        warnings.append(f"{name}: {sum(i < 0 for i in remap)} bones are outside the hierarchy")
        remap = [max(index, 0) for index in remap]

    try:
        handler = MeshHandler(mesh)
        handler.process()
        weights, repaired = remap_weights(handler.m_BoneIndices, handler.m_BoneWeights, remap)
    except Exception as exc:  # noqa: BLE001 — an unrigged part still renders
        warnings.append(f"{name}: skin weights unavailable ({type(exc).__name__})")
        return None
    if weights.vertex_count == 0:
        return None
    if repaired:
        warnings.append(f"{name}: repaired {repaired} vertices with negative weights")

    shipped = [mirror_x_matrix(_flatten_matrix(b)) for b in (getattr(mesh, "m_BindPose", None) or [])]
    return weights, remap, (shipped if len(shipped) == len(remap) else [])


def _local_trs(node: Mapping) -> tuple[tuple, tuple, tuple]:
    p = node.get("m_LocalPosition") or {}
    r = node.get("m_LocalRotation") or {}
    s = node.get("m_LocalScale") or {}
    return (
        (float(p.get("x", 0)), float(p.get("y", 0)), float(p.get("z", 0))),
        (float(r.get("x", 0)), float(r.get("y", 0)), float(r.get("z", 0)), float(r.get("w", 1))),
        (float(s.get("x", 1)), float(s.get("y", 1)), float(s.get("z", 1))),
    )


def _flatten_matrix(matrix) -> tuple[float, ...]:
    """Unity's Matrix4x4 fields to a row-major 16-tuple.

    Unity names them ``eROWCOL``, so ``e01`` is row 0 column 1 — the same
    row-major order :mod:`transform3d` uses. Reading them as column-major
    transposes every bind pose, which mirrors the model along its own diagonal.
    """
    return tuple(
        float(getattr(matrix, f"e{row}{col}")) for row in range(4) for col in range(4)
    )


def _renderer_offset(tree: Mapping, objects: Mapping) -> tuple[float, float, float]:
    """The renderer's own local position — where its skeleton's space sits."""
    game_object = objects.get((tree.get("m_GameObject") or {}).get("m_PathID"))
    if game_object is None:
        return (0.0, 0.0, 0.0)
    for component in game_object.read_typetree().get("m_Component") or []:
        path_id = None
        if isinstance(component, dict):
            path_id = (component.get("component") or {}).get("m_PathID")
        elif isinstance(component, (list, tuple)) and len(component) == 2:
            path_id = (component[1] or {}).get("m_PathID")
        target = objects.get(path_id)
        if target is not None and target.type.name == "Transform":
            local = target.read_typetree().get("m_LocalPosition") or {}
            return (
                float(local.get("x", 0.0)),
                float(local.get("y", 0.0)),
                float(local.get("z", 0.0)),
            )
    return (0.0, 0.0, 0.0)
