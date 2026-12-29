"""Headless SVG preview — proves the timeline animates before an engine exists.

This is deliberately the *cheapest possible renderer*: no graphics stack, no
dependencies, no GPU. It exists to answer one question — does
:meth:`PlaybackModel.sample` produce a board that moves correctly? Every
coordinate bug, every off-by-one-row even-q mistake, every unit that teleports
instead of walking shows up here for the price of opening a file.

It is also the hall's thumbnail source, which is why it takes a time argument
rather than always rendering turn 1.
"""

from __future__ import annotations

import html
from math import cos, radians, sin
from dataclasses import dataclass

from .assets import AssetManifest
from .hexmap import world_from_even_q
from .schema import Hex
from .tracks import PlaybackModel, Snapshot, UnitSnapshot

#: Top-down palette. Deliberately not the game's — this is a diagnostic view.
_GRID = "#2a2f3a"
_GRID_FILL = "#161920"
_BG = "#0e1015"
_TEXT = "#c8cedb"
_MUTED = "#6b7382"
_TEAM_COLOURS = {"player": "#4a90d9", "boss": "#c0392b"}
_BOSS_UNIT = "#e0574a"
_DEAD = "#3a3f4a"


@dataclass(frozen=True)
class PreviewStyle:
    hex_size: float = 26.0
    margin: float = 28.0
    show_labels: bool = True
    show_hp: bool = True
    width: int = 720


def _hex_points(cx: float, cy: float, size: float) -> str:
    """Flat-top hexagon corners, matching hexmap's world convention."""
    corners = []
    for index in range(6):
        angle = index * 60.0
        corners.append(
            f"{cx + size * cos(radians(angle)):.2f},{cy + size * sin(radians(angle)):.2f}"
        )
    return " ".join(corners)


def _centre(hex_: Hex, size: float) -> tuple[float, float]:
    """Board coordinate -> 2D screen point (world x/z, elevation ignored)."""
    world = world_from_even_q(hex_.q, hex_.r, hex_size=size)
    return world.x, world.z


def _lerp(a: float, b: float, alpha: float) -> float:
    return a + (b - a) * alpha


def _unit_point(unit: UnitSnapshot, size: float) -> tuple[float, float]:
    start = _centre(unit.frm, size)
    end = _centre(unit.to, size)
    return _lerp(start[0], end[0], unit.alpha), _lerp(start[1], end[1], unit.alpha)


def _colour(unit: UnitSnapshot) -> str:
    if not unit.alive:
        return _DEAD
    if unit.is_boss or unit.unit_type == "boss":
        return _BOSS_UNIT
    return _TEAM_COLOURS.get(unit.team or "", _MUTED)


def render_svg(
    model: PlaybackModel,
    t: float,
    *,
    style: PreviewStyle | None = None,
    manifest: AssetManifest | None = None,
) -> str:
    """Render one instant of playback as a standalone SVG document."""
    style = style or PreviewStyle()
    size = style.hex_size
    snapshot: Snapshot = model.sample(t)
    scene = model.timeline.scene

    cells = [
        Hex(col, row)
        for col in range(max(scene.board_width, 1))
        for row in range(max(scene.board_height, 1))
    ]
    points = [_centre(c, size) for c in cells] or [(0.0, 0.0)]
    min_x = min(p[0] for p in points) - size - style.margin
    max_x = max(p[0] for p in points) + size + style.margin
    min_y = min(p[1] for p in points) - size - style.margin * 2
    max_y = max(p[1] for p in points) + size + style.margin

    out: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{style.width}" '
        f'viewBox="{min_x:.1f} {min_y:.1f} {max_x - min_x:.1f} {max_y - min_y:.1f}" '
        f'font-family="ui-monospace,monospace">',
        f'<rect x="{min_x:.1f}" y="{min_y:.1f}" width="{max_x - min_x:.1f}" '
        f'height="{max_y - min_y:.1f}" fill="{_BG}"/>',
    ]

    for cell in cells:
        cx, cy = _centre(cell, size)
        out.append(
            f'<polygon points="{_hex_points(cx, cy, size * 0.94)}" '
            f'fill="{_GRID_FILL}" stroke="{_GRID}" stroke-width="1"/>'
        )

    # Boss footprints sit under the units so a 7-hex boss reads as an area.
    for unit in snapshot.units:
        if len(unit.footprint) > 1 and unit.alive:
            for tile in unit.footprint:
                cx, cy = _centre(tile, size)
                out.append(
                    f'<polygon points="{_hex_points(cx, cy, size * 0.94)}" '
                    f'fill="{_BOSS_UNIT}" fill-opacity="0.22" '
                    f'stroke="{_BOSS_UNIT}" stroke-opacity="0.5" stroke-width="1.5"/>'
                )

    for unit in sorted(snapshot.units, key=lambda u: (u.is_boss, u.alive)):
        cx, cy = _unit_point(unit, size)
        binding = manifest.resolve(unit) if manifest is not None else None
        radius = size * 0.42 * (binding.scale if binding else 1.0) ** 0.5
        radius = min(radius, size * 0.9)
        # data-unit makes every combatant addressable — for diffing frames, for
        # tests, and for anything that needs to point at "that one" later.
        out.append(
            f'<circle data-unit="{html.escape(unit.unit_id or "")}" '
            f'cx="{cx:.2f}" cy="{cy:.2f}" r="{radius:.2f}" fill="{_colour(unit)}" '
            f'stroke="#0b0d12" stroke-width="1.5" opacity="{1.0 if unit.alive else 0.35:.2f}"/>'
        )
        if unit.alive and unit.alpha not in (0.0, 1.0):
            sx, sy = _centre(unit.frm, size)
            out.append(
                f'<line x1="{sx:.2f}" y1="{sy:.2f}" x2="{cx:.2f}" y2="{cy:.2f}" '
                f'stroke="{_colour(unit)}" stroke-width="1.5" stroke-dasharray="3 3" '
                f'opacity="0.6"/>'
            )
        if style.show_hp and unit.alive and unit.max_hp:
            # HP can exceed max on buffed units — clamp for display only.
            fraction = max(0.0, min(unit.hp / unit.max_hp, 1.0))
            bar = size * 0.9
            out.append(
                f'<rect x="{cx - bar / 2:.2f}" y="{cy + radius + 2:.2f}" width="{bar:.2f}" '
                f'height="2.5" fill="#000" opacity="0.55"/>'
                f'<rect x="{cx - bar / 2:.2f}" y="{cy + radius + 2:.2f}" '
                f'width="{bar * fraction:.2f}" height="2.5" fill="{_colour(unit)}"/>'
            )
        if style.show_labels and unit.alive:
            label = html.escape((unit.unit_id or "")[:16])
            out.append(
                f'<text x="{cx:.2f}" y="{cy - radius - 4:.2f}" fill="{_MUTED}" '
                f'font-size="7" text-anchor="middle">{label}</text>'
            )

    caption = html.escape(
        f"{scene.board_id or 'board'}  t={snapshot.t:6.2f}s  "
        f"turn {snapshot.turn}  beat {snapshot.beat_index}/{len(model.beats)}"
    )
    out.append(
        f'<text x="{min_x + style.margin:.1f}" y="{min_y + style.margin:.1f}" '
        f'fill="{_TEXT}" font-size="13">{caption}</text>'
    )
    out.append("</svg>")
    return "\n".join(out)


def render_ascii(model: PlaybackModel, t: float) -> str:
    """Terminal preview — the fastest possible sanity check."""
    snapshot = model.sample(t)
    scene = model.timeline.scene
    width = max(scene.board_width, 1)
    height = max(scene.board_height, 1)
    grid = [["." for _ in range(width)] for _ in range(height)]

    for unit in snapshot.units:
        if not unit.alive:
            continue
        target = unit.to if unit.alpha >= 0.5 else unit.frm
        tiles = unit.footprint if len(unit.footprint) > 1 else [target]
        glyph = "#" if (unit.is_boss or unit.unit_type == "boss") else (
            "@" if unit.team == "player" else "x"
        )
        for tile in tiles:
            if 0 <= tile.r < height and 0 <= tile.q < width:
                grid[tile.r][tile.q] = glyph

    header = (
        f"{scene.board_id or 'board'}  t={snapshot.t:.2f}s  "
        f"turn {snapshot.turn}  beat {snapshot.beat_index}/{len(model.beats)}"
    )
    rows = []
    for index, row in enumerate(grid):
        indent = "" if index % 2 == 0 else " "
        rows.append(f"{indent}{' '.join(row)}")
    legend = "@ player   x enemy   # boss(footprint)   . empty"
    return "\n".join([header, "", *rows, "", legend])


def frame_times(model: PlaybackModel, count: int) -> list[float]:
    """``count`` evenly spaced sample times across the whole playback."""
    if count < 1:
        raise ValueError("count must be >= 1")
    if count == 1:
        return [0.0]
    step = model.duration / (count - 1)
    return [index * step for index in range(count)]
