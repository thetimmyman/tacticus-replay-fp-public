"""Decoding Unity's Mecanim animation clips.

The shipped clips have **no readable curves**. ``m_RotationCurves``,
``m_PositionCurves`` and friends are all empty; everything lives in
``m_MuscleClip.m_Clip.data`` as three packed binary sections, and UnityPy has
no decoder for them. This module is that decoder.

A clip's curves are numbered in one flat space, split across three sections in
this order:

``m_StreamedClip``
    Sparse, keyframed, cubic. A flat ``uint32`` array holding frames of
    ``(time, count, [curve index, 4 coefficients] * count)``. The coefficients
    are a cubic in ``dx = t - frame_time``, which is not documented anywhere —
    it is *verified*: evaluating frame ``i``'s cubic at the next frame's offset
    reproduces that frame's constant term to 8e-9 across the corpus. Curves
    appear only in frames where they change, so each is gathered into its own
    key list.
``m_DenseClip``
    Uniformly sampled floats at ``m_SampleRate``. Cheap and dumb.
``m_ConstantClip``
    One value for the whole clip. In practice most of it: 553 of the Captain's
    776 curves never move.

Curve indices map to *bones* through ``m_ClipBindingConstant.genericBindings``,
whose ``path`` field is the same hash the mesh stores in ``m_BoneNameHashes``.
All 88 of the Captain's bones match exactly, which is what makes the whole
reconstruction possible without resolving Unity's transform paths by name.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Mapping, Sequence

#: Binding attribute ids, and how many curves each consumes.
BIND_POSITION = 1
BIND_ROTATION = 2
BIND_SCALE = 3
BIND_EULER = 4
_CURVE_WIDTH = {BIND_POSITION: 3, BIND_ROTATION: 4, BIND_SCALE: 3, BIND_EULER: 3}

#: Unity brackets a streamed clip with sentinel frames at -FLT_MAX and +inf,
#: used for tangent estimation. Evaluating a cubic across a 3.4e38 gap produces
#: numbers no float survives, so they are dropped on the way in.
_SENTINEL_LIMIT = 1e30


def curve_width(attribute: int) -> int:
    return _CURVE_WIDTH.get(attribute, 1)


@dataclass(frozen=True)
class Binding:
    """One animated property of one bone."""

    path: int
    attribute: int
    first_curve: int

    @property
    def width(self) -> int:
        return curve_width(self.attribute)


def layout(bindings: Sequence[Mapping]) -> tuple[Binding, ...]:
    """Assign each binding its slice of the flat curve space, in order."""
    out: list[Binding] = []
    cursor = 0
    for raw in bindings:
        attribute = int(raw.get("attribute", 0))
        out.append(Binding(path=int(raw.get("path", 0)), attribute=attribute, first_curve=cursor))
        cursor += curve_width(attribute)
    return tuple(out)


def total_curves(bindings: Sequence[Binding]) -> int:
    return sum(b.width for b in bindings)


# --------------------------------------------------------------------------
# streamed
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class CubicKey:
    """A cubic segment starting at ``time``, in ``dx`` from that time."""

    time: float
    coeff: tuple[float, float, float, float]

    def at(self, dx: float) -> float:
        c0, c1, c2, c3 = self.coeff
        return ((c0 * dx + c1) * dx + c2) * dx + c3


def decode_streamed(words: Sequence[int]) -> dict[int, list[CubicKey]]:
    """Unpack the streamed section into per-curve key lists.

    Raises on a truncated or malformed stream rather than returning a partial
    animation: half a decoded clip renders as a unit tearing itself apart, and
    is much harder to recognise as a parse failure than an exception is.
    """
    if not words:
        return {}
    count = len(words)
    blob = struct.pack(f"<{count}I", *(int(w) & 0xFFFFFFFF for w in words))
    floats = struct.unpack(f"<{count}f", blob)
    ints = struct.unpack(f"<{count}I", blob)

    curves: dict[int, list[CubicKey]] = {}
    cursor = 0
    while cursor + 2 <= count:
        time = floats[cursor]
        keys = ints[cursor + 1]
        cursor += 2
        if cursor + keys * 5 > count:
            raise ValueError(f"streamed clip truncated: {keys} keys at word {cursor}")
        usable = math.isfinite(time) and abs(time) < _SENTINEL_LIMIT
        for _ in range(keys):
            if usable:
                index = ints[cursor]
                curves.setdefault(index, []).append(
                    CubicKey(time=time, coeff=tuple(floats[cursor + 1 : cursor + 5]))  # type: ignore[arg-type]
                )
            cursor += 5

    for keylist in curves.values():
        keylist.sort(key=lambda k: k.time)
    return curves


def sample_streamed(keys: Sequence[CubicKey], t: float) -> float:
    """Evaluate one streamed curve, holding the end values outside its range."""
    if not keys:
        return 0.0
    if t <= keys[0].time:
        return keys[0].coeff[3]

    low, high = 0, len(keys) - 1
    while low + 1 < high:
        mid = (low + high) // 2
        if keys[mid].time <= t:
            low = mid
        else:
            high = mid
    key = keys[high] if keys[high].time <= t else keys[low]
    return key.at(t - key.time)


# --------------------------------------------------------------------------
# the whole clip
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Clip:
    """One decoded animation, sampleable at any time."""

    name: str
    duration: float
    bindings: tuple[Binding, ...]
    streamed: dict[int, list[CubicKey]]
    dense: tuple[float, ...]
    dense_curves: int
    dense_frames: int
    dense_rate: float
    dense_begin: float
    constant: tuple[float, ...]
    streamed_count: int

    @property
    def dense_offset(self) -> int:
        return self.streamed_count

    @property
    def constant_offset(self) -> int:
        return self.streamed_count + self.dense_curves

    @property
    def animated_curves(self) -> int:
        """Curves that actually move. The rest are constant for the whole clip."""
        return self.streamed_count + self.dense_curves

    def value(self, curve: int, t: float) -> float:
        if curve < self.dense_offset:
            return sample_streamed(self.streamed.get(curve, ()), t)
        if curve < self.constant_offset:
            return self._dense(curve - self.dense_offset, t)
        index = curve - self.constant_offset
        return self.constant[index] if index < len(self.constant) else 0.0

    def _dense(self, index: int, t: float) -> float:
        if self.dense_frames <= 0 or self.dense_curves <= 0:
            return 0.0
        # Linear between samples: dense curves are already at 30 Hz, and a
        # cubic through them would invent motion the animator did not author.
        position = (t - self.dense_begin) * self.dense_rate
        frame = int(math.floor(position))
        if frame < 0:
            frame, blend = 0, 0.0
        elif frame >= self.dense_frames - 1:
            frame, blend = self.dense_frames - 1, 0.0
        else:
            blend = position - frame
        base = frame * self.dense_curves + index
        value = self.dense[base]
        if blend > 0.0:
            value += (self.dense[base + self.dense_curves] - value) * blend
        return value

    def pose(self, t: float) -> dict[int, dict[int, tuple[float, ...]]]:
        """``{bone path hash: {attribute: values}}`` at time ``t``."""
        out: dict[int, dict[int, tuple[float, ...]]] = {}
        for binding in self.bindings:
            values = tuple(
                self.value(binding.first_curve + i, t) for i in range(binding.width)
            )
            out.setdefault(binding.path, {})[binding.attribute] = values
        return out

    def moving_paths(self) -> set[int]:
        """Bones with at least one non-constant curve.

        Most bones never move in a given clip, and baking a full pose per frame
        for all of them multiplies the output by three for no visible gain.
        """
        moving: set[int] = set()
        for binding in self.bindings:
            span = range(binding.first_curve, binding.first_curve + binding.width)
            if any(curve < self.constant_offset for curve in span):
                moving.add(binding.path)
        return moving


def decode_clip(tree: Mapping) -> Clip:
    """Decode one ``AnimationClip`` typetree.

    Validates that the bindings and the packed sections agree on how many
    curves exist. They are written by the same exporter and describe the same
    data, so a mismatch means the layout assumption is wrong — and a wrong
    layout produces a clip that decodes cleanly and animates nonsense.
    """
    muscle = tree.get("m_MuscleClip") or {}
    data = (muscle.get("m_Clip") or {}).get("data") or {}
    streamed_raw = data.get("m_StreamedClip") or {}
    dense_raw = data.get("m_DenseClip") or {}
    constant_raw = data.get("m_ConstantClip") or {}

    bindings = layout((tree.get("m_ClipBindingConstant") or {}).get("genericBindings") or [])
    streamed_count = int(streamed_raw.get("curveCount", 0))
    dense_curves = int(dense_raw.get("m_CurveCount", 0))
    constant = tuple(float(v) for v in (constant_raw.get("data") or []))

    declared = streamed_count + dense_curves + len(constant)
    implied = total_curves(bindings)
    if declared != implied:
        raise ValueError(
            f"clip {tree.get('m_Name')!r}: bindings imply {implied} curves, "
            f"sections hold {declared}"
        )

    return Clip(
        name=str(tree.get("m_Name") or ""),
        duration=float(muscle.get("m_StopTime") or 0.0),
        bindings=bindings,
        streamed=decode_streamed(streamed_raw.get("data") or []),
        dense=tuple(float(v) for v in (dense_raw.get("m_SampleArray") or [])),
        dense_curves=dense_curves,
        dense_frames=int(dense_raw.get("m_FrameCount", 0)),
        dense_rate=float(dense_raw.get("m_SampleRate") or 30.0),
        dense_begin=float(dense_raw.get("m_BeginTime") or 0.0),
        constant=constant,
        streamed_count=streamed_count,
    )
