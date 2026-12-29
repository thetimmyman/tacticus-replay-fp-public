"""Hex math is pure, cheap to test, and catastrophic to get subtly wrong."""

from __future__ import annotations

import math

import pytest

from replay_fp.hexmap import (
    Axial,
    axial_from_even_q,
    distance,
    even_q_from_axial,
    neighbours,
    world_from_even_q,
)


@pytest.mark.parametrize(
    ("col", "row", "expected"),
    [
        (0, 0, Axial(0, 0)),
        (0, 3, Axial(0, 3)),
        # Even columns shift down by half a step under even-q; odd columns do not.
        (2, 4, Axial(2, 3)),
        (1, 4, Axial(1, 3)),
        (3, 7, Axial(3, 5)),
    ],
)
def test_even_q_to_axial(col: int, row: int, expected: Axial) -> None:
    assert axial_from_even_q(col, row) == expected


@pytest.mark.parametrize("col", range(-4, 8))
@pytest.mark.parametrize("row", range(-4, 8))
def test_even_q_roundtrip(col: int, row: int) -> None:
    """Offset -> axial -> offset must be lossless for every board coordinate."""
    assert even_q_from_axial(axial_from_even_q(col, row)) == (col, row)


def test_origin_maps_to_world_origin() -> None:
    assert world_from_even_q(0, 0).as_tuple() == (0.0, 0.0, 0.0)


def test_elevation_raises_y_only() -> None:
    flat = world_from_even_q(2, 4, elevation=0)
    high = world_from_even_q(2, 4, elevation=3, elevation_step=0.5)
    assert (high.x, high.z) == (flat.x, flat.z)
    assert high.y == pytest.approx(1.5)


def test_adjacent_hexes_are_one_hex_apart_in_world_space() -> None:
    """Every neighbour of a flat-top hex sits at the same centre distance."""
    origin = axial_from_even_q(3, 3)
    base = world_from_even_q(*even_q_from_axial(origin))
    spacing = {
        round(
            math.dist(
                base.as_tuple(),
                world_from_even_q(*even_q_from_axial(n)).as_tuple(),
            ),
            6,
        )
        for n in neighbours(origin)
    }
    assert len(spacing) == 1, f"neighbours are not equidistant: {spacing}"


def test_hex_distance() -> None:
    assert distance(Axial(0, 0), Axial(0, 0)) == 0
    for neighbour in neighbours(Axial(0, 0)):
        assert distance(Axial(0, 0), neighbour) == 1
    assert distance(Axial(0, 0), Axial(3, 0)) == 3
