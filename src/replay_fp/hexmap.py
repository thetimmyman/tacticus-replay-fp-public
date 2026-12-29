"""Hex coordinates -> world space.

Tacticus boards are **even-q offset** hexes (the engine's parity rules are the
source of truth; this module mirrors them for rendering only).

Pipeline:  even-q offset (q=column, r=row)  ->  axial  ->  world (x, y, z)

World convention is **Y-up, flat-top hexes** — Godot's convention, and a
one-line swap for anything else. Elevation from the board's per-cell
``elevation`` field maps to +Y, which is the whole point of doing this in 3D:
on the 2D grid elevation is a number, at eye height it is a hill you look up at.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

SQRT3 = math.sqrt(3.0)

#: Centre-to-corner distance of one hex, in world units (metres).
DEFAULT_HEX_SIZE = 1.0
#: World height of one elevation step.
DEFAULT_ELEVATION_STEP = 0.5


@dataclass(frozen=True, slots=True)
class Axial:
    q: int
    r: int


@dataclass(frozen=True, slots=True)
class Vec3:
    x: float
    y: float
    z: float

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)


def axial_from_even_q(col: int, row: int) -> Axial:
    """Convert even-q offset coordinates to axial.

    Even-q shoves *even* columns down by a half step, which is the opposite of
    odd-q. Getting this backwards yields a board that looks right in isolation
    and is off-by-one-row on every other column — the classic silent failure.
    """
    return Axial(q=col, r=row - (col + (col & 1)) // 2)


def even_q_from_axial(axial: Axial) -> tuple[int, int]:
    """Inverse of :func:`axial_from_even_q`. Returns ``(col, row)``."""
    return axial.q, axial.r + (axial.q + (axial.q & 1)) // 2


def world_from_axial(
    axial: Axial,
    *,
    elevation: int = 0,
    hex_size: float = DEFAULT_HEX_SIZE,
    elevation_step: float = DEFAULT_ELEVATION_STEP,
) -> Vec3:
    """Axial hex -> world position (flat-top, Y-up)."""
    x = hex_size * 1.5 * axial.q
    z = hex_size * SQRT3 * (axial.r + axial.q / 2.0)
    return Vec3(x=x, y=elevation * elevation_step, z=z)


def world_from_even_q(
    col: int,
    row: int,
    *,
    elevation: int = 0,
    hex_size: float = DEFAULT_HEX_SIZE,
    elevation_step: float = DEFAULT_ELEVATION_STEP,
) -> Vec3:
    """Board coordinates straight to world space."""
    return world_from_axial(
        axial_from_even_q(col, row),
        elevation=elevation,
        hex_size=hex_size,
        elevation_step=elevation_step,
    )


AXIAL_NEIGHBOURS = (
    Axial(1, 0),
    Axial(1, -1),
    Axial(0, -1),
    Axial(-1, 0),
    Axial(-1, 1),
    Axial(0, 1),
)


def neighbours(axial: Axial) -> list[Axial]:
    """The six axial neighbours, in a stable order."""
    return [Axial(axial.q + d.q, axial.r + d.r) for d in AXIAL_NEIGHBOURS]


def distance(a: Axial, b: Axial) -> int:
    """Hex distance between two axial coordinates."""
    dq, dr = a.q - b.q, a.r - b.r
    return (abs(dq) + abs(dq + dr) + abs(dr)) // 2
