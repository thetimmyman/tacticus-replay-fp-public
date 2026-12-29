"""Just enough 4x4 linear algebra, in pure Python.

Deliberately not a dependency. Playback already ships with none, and the amount
of matrix work here — a few hundred thousand multiplies during one bake — does
not justify pulling numpy into a package whose selling point is that it needs
nothing.

Matrices are **row-major, column-vector** (``m[row][col]``, point transformed as
``M · v``), which is Unity's convention and therefore the convention the shipped
bind poses are already in. Quaternions are ``(x, y, z, w)``, also Unity's order.
"""

from __future__ import annotations

import math
from typing import Sequence

#: A 4x4 matrix as 16 floats, row-major.
Mat4 = tuple[float, ...]
Vec = tuple[float, float, float]
Quat = tuple[float, float, float, float]

IDENTITY: Mat4 = (
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
)


def multiply(a: Mat4, b: Mat4) -> Mat4:
    """``a · b`` — apply b first, then a."""
    out = []
    for row in range(4):
        base = row * 4
        for col in range(4):
            out.append(
                a[base] * b[col]
                + a[base + 1] * b[4 + col]
                + a[base + 2] * b[8 + col]
                + a[base + 3] * b[12 + col]
            )
    return tuple(out)


def from_trs(position: Vec, rotation: Quat, scale: Vec) -> Mat4:
    """Compose translate * rotate * scale, the order Unity stores them in."""
    x, y, z, w = rotation
    sx, sy, sz = scale
    return (
        (1.0 - 2.0 * (y * y + z * z)) * sx, (2.0 * (x * y - z * w)) * sy, (2.0 * (x * z + y * w)) * sz, position[0],
        (2.0 * (x * y + z * w)) * sx, (1.0 - 2.0 * (x * x + z * z)) * sy, (2.0 * (y * z - x * w)) * sz, position[1],
        (2.0 * (x * z - y * w)) * sx, (2.0 * (y * z + x * w)) * sy, (1.0 - 2.0 * (x * x + y * y)) * sz, position[2],
        0.0, 0.0, 0.0, 1.0,
    )


def transform_point(m: Mat4, p: Vec) -> Vec:
    return (
        m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3],
        m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7],
        m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11],
    )


def transform_direction(m: Mat4, v: Vec) -> Vec:
    """Rotate/scale without translating — for normals and axes."""
    return (
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[4] * v[0] + m[5] * v[1] + m[6] * v[2],
        m[8] * v[0] + m[9] * v[1] + m[10] * v[2],
    )


def inverse(m: Mat4) -> Mat4:
    """General 4x4 inverse by cofactors.

    General rather than the rigid-body shortcut, because these matrices carry
    non-uniform scale — the game's prefabs scale bones, and an inverse that
    assumes orthonormality silently skews the result rather than failing.
    """
    a = [list(m[i * 4 : i * 4 + 4]) for i in range(4)]
    inv = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]

    for col in range(4):
        pivot = max(range(col, 4), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) < 1e-12:
            raise ValueError("matrix is singular")
        a[col], a[pivot] = a[pivot], a[col]
        inv[col], inv[pivot] = inv[pivot], inv[col]

        scale = a[col][col]
        a[col] = [v / scale for v in a[col]]
        inv[col] = [v / scale for v in inv[col]]

        for row in range(4):
            if row == col:
                continue
            factor = a[row][col]
            if factor == 0.0:
                continue
            a[row] = [v - factor * w for v, w in zip(a[row], a[col])]
            inv[row] = [v - factor * w for v, w in zip(inv[row], inv[col])]

    return tuple(value for row in inv for value in row)


# --------------------------------------------------------------------------
# handedness
# --------------------------------------------------------------------------


def mirror_x_point(p: Sequence[float]) -> Vec:
    """Unity -> the exported mesh's space.

    UnityPy's OBJ exporter converts handedness by negating X on every vertex
    and reversing winding. Bones have to make the same trip or the skeleton
    ends up mirrored relative to the skin it is supposed to move.
    """
    return (-p[0], p[1], p[2])


def mirror_x_quat(q: Sequence[float]) -> Quat:
    """The rotation that survives negating X.

    Reflecting an axis-angle rotation through the YZ plane maps the axis to
    ``(-ax, ay, az)`` **and negates the angle**, because the reflection flips
    handedness. Negating the angle negates the vector part, so the two sign
    changes cancel on x and compound on y and z: ``(x, -y, -z, w)``.

    Getting this wrong is subtle — the model still animates, and every joint
    bends the wrong way.
    """
    return (q[0], -q[1], -q[2], q[3])


#: Reflection through the YZ plane, as a matrix. Its own inverse.
MIRROR_X: Mat4 = (
    -1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
)


def mirror_x_matrix(m: Mat4) -> Mat4:
    """Conjugate a transform into mirrored space: ``M · m · M``."""
    return multiply(MIRROR_X, multiply(m, MIRROR_X))


def decompose(m: Mat4) -> tuple[Vec, Quat, Vec]:
    """Split a matrix back into translate / rotate / scale.

    Needed because a renderer's bone pose is three separate channels, not a
    matrix, so anything composed here has to survive the trip back. Shear
    cannot survive it — :func:`recompose_error` is the check that it did.
    """
    position = (m[3], m[7], m[11])
    columns = [(m[0], m[4], m[8]), (m[1], m[5], m[9]), (m[2], m[6], m[10])]
    scale = tuple(math.sqrt(sum(c * c for c in col)) or 1.0 for col in columns)

    r = [[columns[c][row] / scale[c] for c in range(3)] for row in range(3)]
    trace = r[0][0] + r[1][1] + r[2][2]
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        quat = ((r[2][1] - r[1][2]) / s, (r[0][2] - r[2][0]) / s, (r[1][0] - r[0][1]) / s, 0.25 * s)
    elif r[0][0] > r[1][1] and r[0][0] > r[2][2]:
        s = math.sqrt(1.0 + r[0][0] - r[1][1] - r[2][2]) * 2.0
        quat = (0.25 * s, (r[0][1] + r[1][0]) / s, (r[0][2] + r[2][0]) / s, (r[2][1] - r[1][2]) / s)
    elif r[1][1] > r[2][2]:
        s = math.sqrt(1.0 + r[1][1] - r[0][0] - r[2][2]) * 2.0
        quat = ((r[0][1] + r[1][0]) / s, 0.25 * s, (r[1][2] + r[2][1]) / s, (r[0][2] - r[2][0]) / s)
    else:
        s = math.sqrt(1.0 + r[2][2] - r[0][0] - r[1][1]) * 2.0
        quat = ((r[0][2] + r[2][0]) / s, (r[1][2] + r[2][1]) / s, 0.25 * s, (r[1][0] - r[0][1]) / s)

    return position, normalise_quat(quat), scale  # type: ignore[return-value]


def recompose_error(m: Mat4) -> float:
    """How much a matrix loses in the round trip through TRS.

    Non-zero means shear, which three channels cannot represent. Worth
    measuring rather than assuming: a sheared bone silently renders as a
    slightly wrong one, and the wrongness compounds down the chain.
    """
    position, rotation, scale = decompose(m)
    return max(abs(a - b) for a, b in zip(from_trs(position, rotation, scale), m))


def normalise_quat(q: Sequence[float]) -> Quat:
    length = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    if length < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    return (q[0] / length, q[1] / length, q[2] / length, q[3] / length)
