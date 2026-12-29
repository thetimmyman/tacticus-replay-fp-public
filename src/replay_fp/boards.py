"""Real board geometry, extracted from the game build.

Replay captures carry a board id and its dimensions but no terrain, which is why
the first grey-box was flat. The engine checkout ships the extracted article:
``docs/board-data/guild-boss-boards/board_visuals.json`` holds 125 boards with
a **per-tile logical elevation**, the game's own hex world radius, and the
source artwork.

Layout contract (from the file's own ``centers_layout`` field)::

    centers: row-major [x, y, visual_col, visual_row, logical_elevation]

Row-major over the LOGICAL grid: ``index = row * logical_width + col``. Verified
across every board — each one has ``len(centers) == width * height``, with
visual_col ascending inside each row and visual_row constant. The x/y and
visual_* values describe the 2D presentation and are not needed here; the fifth
value is.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterator

from . import bridge

BOARD_DATA_DIR = Path("docs/board-data/guild-boss-boards")
#: The engine ships one unversioned file of each kind. Checkouts from before
#: its canonical asset producers (2026-09) used versioned names instead.
VISUALS_NAME = "board_visuals.json"
TILES_NAME = "boards.json"
VISUALS_GLOB = "board_visuals_*.json"
TILES_GLOB = "boards_*_real.json"

#: Vertical offset per tile type, as a FRACTION of one elevation level.
#:
#: This is the one part of the board pipeline that is INTERPRETATION rather than
#: extraction. The game encodes a trench as a tile *type* at the same elevation
#: as the grass beside it — there is no sub-level height in the data — so a
#: trench renders flat unless something sinks it. These values are chosen to
#: read correctly at a 1.75m eye line (one level is ~1.29m), not measured.
TILE_RELIEF: dict[str, float] = {
    "Trench": -0.55,      # waist-deep: you stand IN it
    "Water": -0.35,
    "BrokenIce": -0.15,
    "Block": 0.80,        # an obstruction, not floor
    "Bridge": 0.0,        # the bridge deck IS the surface
    "Grass": 0.0,
    "Swamp": 0.0,
    "DryBush": 0.0,
    "FirstAid": 0.0,
}

#: Fallback world height of one elevation step, if the constants are absent.
FALLBACK_ELEVATION_STEP = 0.5
#: Fallback hex centre-to-corner, if the constants are absent.
FALLBACK_HEX_RADIUS = 2.0


@dataclass(frozen=True)
class BoardGeometry:
    """One board's playable grid."""

    board_id: str
    width: int
    height: int
    #: Row-major logical elevation, one entry per cell.
    elevations: tuple[int, ...]
    hex_world_radius: float = FALLBACK_HEX_RADIUS
    elevation_step: float = FALLBACK_ELEVATION_STEP
    profile: str | None = None
    image: str | None = None
    #: Per-cell UV centre into the board artwork, row-major, same order as
    #: ``elevations``. Empty when the board carries no texture coordinates.
    uvs: tuple[tuple[float, float], ...] = ()
    #: Six UV offsets, one per hex corner, matching the world corner order used
    #: by the renderer (angle 0, 60, ... 300). Sign-corrected — see
    #: :func:`_uv_corners`.
    uv_corners: tuple[tuple[float, float], ...] = ()
    #: Row-major tile type per cell, e.g. "Grass" / "Trench" / "Block".
    tile_ids: tuple[str, ...] = ()
    #: Row-major surface offset in WORLD units, from :data:`TILE_RELIEF`.
    surface_offsets: tuple[float, ...] = ()

    def tile_at(self, q: int, r: int) -> str | None:
        if not self.tile_ids or not (0 <= q < self.width and 0 <= r < self.height):
            return None
        return self.tile_ids[r * self.width + q]

    def surface_offset_at(self, q: int, r: int) -> float:
        if not self.surface_offsets or not (0 <= q < self.width and 0 <= r < self.height):
            return 0.0
        return self.surface_offsets[r * self.width + q]

    @property
    def has_tile_types(self) -> bool:
        return bool(self.tile_ids)

    def uv_at(self, q: int, r: int) -> tuple[float, float] | None:
        if not self.uvs or not (0 <= q < self.width and 0 <= r < self.height):
            return None
        return self.uvs[r * self.width + q]

    @property
    def has_texture(self) -> bool:
        return bool(self.image and self.uvs and self.uv_corners)

    def elevation_at(self, q: int, r: int) -> int:
        """Elevation of a logical cell; 0 outside the grid."""
        if not (0 <= q < self.width and 0 <= r < self.height):
            return 0
        return self.elevations[r * self.width + q]

    def cells(self) -> Iterator[tuple[int, int, int]]:
        """Yield ``(q, r, elevation)`` for every cell."""
        for r in range(self.height):
            for q in range(self.width):
                yield q, r, self.elevations[r * self.width + q]

    @property
    def levels(self) -> tuple[int, ...]:
        return tuple(sorted(set(self.elevations)))

    @property
    def is_flat(self) -> bool:
        return len(self.levels) <= 1


def _profile_for(constants: dict, layout: dict) -> dict | None:
    """The camera profile whose ``name`` matches this board's."""
    wanted = layout.get("projection_profile")
    for profile in (constants.get("profiles") or {}).values():
        if profile.get("name") == wanted:
            return profile
    return None


def _derive_elevation_step(constants: dict, layout: dict) -> float:
    """World height of one elevation level, from the game's camera.

    The naive reading — ``elevation_pixels`` divided by the HORIZONTAL pixel
    scale — is wrong by 2.7x, because a world-vertical offset does not project
    onto a tilted camera at the same rate a horizontal one does. It made every
    board far too flat, so cliffs read as kerbs.

    The board is drawn by an orthographic camera at ``(0, camera_y, camera_z)``
    looking at the origin, with an extra ``vertical_scale`` squash. For that
    camera, world +Y lands on screen-up at ``|camera_z| / dist`` and world +Z at
    ``camera_y / dist``. So::

        px_per_world_x = hex_width / (2 * hex_world_radius)
        px_screen_v    = px_per_world_x * vertical_scale
        step           = elevation_pixels / ((|cz| / dist) * px_screen_v)

    This model is not a guess: it reproduces each profile's published
    ``hex_height`` from ``sqrt(3) * radius`` to within 0.001px on both profiles,
    which is asserted in the tests.
    """
    elevation_pixels = float(constants.get("elevation_pixels") or 0.0)
    hex_width = float(layout.get("hex_width") or 0.0)
    radius = float(constants.get("hex_world_radius") or FALLBACK_HEX_RADIUS)
    profile = _profile_for(constants, layout)
    if profile is None or min(elevation_pixels, hex_width, radius) <= 0:
        return FALLBACK_ELEVATION_STEP

    camera_y = float(profile.get("camera_y") or 0.0)
    camera_z = float(profile.get("camera_z") or 0.0)
    vertical_scale = float(profile.get("vertical_scale") or 1.0)
    distance = math.hypot(camera_y, camera_z)
    if distance <= 0 or vertical_scale <= 0:
        return FALLBACK_ELEVATION_STEP

    y_to_screen = abs(camera_z) / distance
    px_screen_v = (hex_width / (2.0 * radius)) * vertical_scale
    if y_to_screen <= 0 or px_screen_v <= 0:
        return FALLBACK_ELEVATION_STEP
    return round(elevation_pixels / (y_to_screen * px_screen_v), 4)


def predicted_hex_height(constants: dict, layout: dict) -> float | None:
    """Reproduce the published ``hex_height`` from the camera model.

    Exists purely so the projection maths can be checked against the file's own
    numbers rather than believed.
    """
    profile = _profile_for(constants, layout)
    hex_width = float(layout.get("hex_width") or 0.0)
    radius = float(constants.get("hex_world_radius") or 0.0)
    if profile is None or hex_width <= 0 or radius <= 0:
        return None
    camera_y = float(profile.get("camera_y") or 0.0)
    camera_z = float(profile.get("camera_z") or 0.0)
    vertical_scale = float(profile.get("vertical_scale") or 1.0)
    distance = math.hypot(camera_y, camera_z)
    if distance <= 0:
        return None
    z_to_screen = camera_y / distance
    px_screen_v = (hex_width / (2.0 * radius)) * vertical_scale
    return math.sqrt(3.0) * radius * z_to_screen * px_screen_v


def _uv_corners(layout: dict) -> tuple[tuple[float, float], ...]:
    """UV offsets for the six corners of a hex cap.

    The artwork's y axis runs OPPOSITE to the board's r axis — logical row 0
    sits at the BOTTOM of the texture (r=0 at y=1675.9, r=9 at y=333.9 on
    GB_Riptide_01). So the v offset is negated against the world z offset;
    without that the board renders mirrored front-to-back, which looks entirely
    plausible and is wrong.

    Baked here rather than in GDScript so the renderer does no coordinate
    reasoning at all.
    """
    texture_w = float(layout.get("texture_width") or 0.0)
    texture_h = float(layout.get("texture_height") or 0.0)
    hex_w = float(layout.get("hex_width") or 0.0)
    hex_h = float(layout.get("hex_height") or 0.0)
    if min(texture_w, texture_h, hex_w, hex_h) <= 0:
        return ()
    u_radius = (hex_w / 2.0) / texture_w
    v_radius = (hex_h / 2.0) / texture_h
    corners = []
    for index in range(6):
        angle = math.radians(index * 60.0)
        corners.append(
            (
                round(u_radius * math.cos(angle), 6),
                round(-v_radius * math.sin(angle), 6),
            )
        )
    return tuple(corners)


def _tile_ids(board: dict | None, width: int, height: int) -> tuple[str, ...]:
    """Row-major tile types, TRANSPOSED from the logical file's layout.

    That file states its own contract: ``tiles[col][row] - outer is column``,
    which is the opposite of the visuals file's row-major ``centers``. Reading
    one with the other's indexing transposes the board. This is not guesswork:
    the two extractions' elevations agree on all 8,722 cells of all 130 boards
    under exactly this transposition, which would fail loudly otherwise.
    """
    if not board:
        return ()
    grid = board.get("tiles") or []
    if len(grid) != width or any(len(column) != height for column in grid):
        return ()
    return tuple(
        str((grid[q][r] or {}).get("tile_id") or "") for r in range(height) for q in range(width)
    )


def _uvs(centers: list, layout: dict) -> tuple[tuple[float, float], ...]:
    """Per-cell UV centres. The stored x/y already include the elevation
    offset, so they point at where the tile's top face is actually drawn."""
    texture_w = float(layout.get("texture_width") or 0.0)
    texture_h = float(layout.get("texture_height") or 0.0)
    if texture_w <= 0 or texture_h <= 0:
        return ()
    return tuple(
        (round(float(entry[0]) / texture_w, 6), round(float(entry[1]) / texture_h, 6))
        for entry in centers
    )


def _find_board_file(
    engine_root: str | Path | None, name: str, versioned: str
) -> Path | None:
    """``name`` in the engine's board data, else the newest ``versioned`` match."""
    if engine_root is not None:
        root = Path(engine_root)
    elif bridge.is_available():
        root = bridge.engine_path()
    else:
        return None
    directory = root / BOARD_DATA_DIR
    if (directory / name).is_file():
        return directory / name
    found = sorted(directory.glob(versioned))
    return found[-1] if found else None


class BoardLibrary:
    """All extracted boards, keyed by the id replays use."""

    def __init__(self, boards: dict[str, BoardGeometry], source: Path | None = None) -> None:
        self._boards = boards
        self.source = source

    def __len__(self) -> int:
        return len(self._boards)

    def __contains__(self, board_id: object) -> bool:
        return board_id in self._boards

    def get(self, board_id: str | None) -> BoardGeometry | None:
        return self._boards.get(board_id) if board_id else None

    def ids(self) -> list[str]:
        return sorted(self._boards)

    def resolve_image(self, geometry: BoardGeometry | None) -> Path | None:
        """Absolute path to a board's artwork, if both are on disk.

        Image paths in the manifest are relative to the visuals JSON's own
        directory, so this only works on a library loaded from a real file.
        """
        if geometry is None or not geometry.image or self.source is None:
            return None
        candidate = self.source.parent / geometry.image
        return candidate if candidate.is_file() else None

    @staticmethod
    def find_visuals(engine_root: Path | None = None) -> Path | None:
        """The engine's ``board_visuals.json``, else its newest versioned one."""
        return _find_board_file(engine_root, VISUALS_NAME, VISUALS_GLOB)

    @staticmethod
    def find_tiles(engine_root: Path | None = None) -> Path | None:
        """The engine's ``boards.json`` — the logical board with tile types."""
        return _find_board_file(engine_root, TILES_NAME, TILES_GLOB)

    @classmethod
    def from_payload(
        cls, payload: dict, source: Path | None = None, tiles: dict | None = None
    ) -> "BoardLibrary":
        constants = payload.get("projection_constants") or {}
        radius = float(constants.get("hex_world_radius") or FALLBACK_HEX_RADIUS)
        boards: dict[str, BoardGeometry] = {}

        for board_id, raw in (payload.get("boards") or {}).items():
            layout = raw.get("layout") or {}
            centers = layout.get("centers") or []
            width = int(layout.get("logical_width") or 0)
            height = int(layout.get("logical_height") or 0)
            # A board whose centre count disagrees with its own dimensions is
            # not something to guess at — skip it rather than misplace terrain.
            if width <= 0 or height <= 0 or len(centers) != width * height:
                continue
            image = (raw.get("image") or {}).get("path")
            step = _derive_elevation_step(constants, layout)
            tile_ids = _tile_ids((tiles or {}).get(board_id), width, height)
            boards[board_id] = BoardGeometry(
                board_id=board_id,
                width=width,
                height=height,
                elevations=tuple(int(entry[4]) for entry in centers),
                hex_world_radius=radius,
                elevation_step=step,
                profile=layout.get("projection_profile"),
                image=image,
                uvs=_uvs(centers, layout),
                uv_corners=_uv_corners(layout),
                tile_ids=tile_ids,
                surface_offsets=tuple(
                    round(TILE_RELIEF.get(name, 0.0) * step, 4) for name in tile_ids
                ),
            )
        return cls(boards, source)

    @classmethod
    def load(
        cls, path: str | Path | None = None, tiles_path: str | Path | None = None
    ) -> "BoardLibrary":
        """Load from explicit files, or discover them in the engine checkout."""
        target = Path(path) if path is not None else cls.find_visuals()
        if target is None or not target.is_file():
            return cls({}, None)
        payload = json.loads(target.read_text(encoding="utf-8"))

        tiles_target = Path(tiles_path) if tiles_path is not None else cls.find_tiles()
        tiles = None
        if tiles_target is not None and tiles_target.is_file():
            tiles = (json.loads(tiles_target.read_text(encoding="utf-8")) or {}).get("boards")
        return cls.from_payload(payload, target, tiles)


@lru_cache(maxsize=1)
def default_library() -> BoardLibrary:
    """Process-wide library, discovered once. Empty when unavailable."""
    return BoardLibrary.load()
