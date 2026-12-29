"""Board geometry: row-major indexing is the whole ballgame.

Get the index wrong and terrain is transposed — every unit stands on the wrong
height and the board still looks superficially fine.
"""

from __future__ import annotations

import json

import pytest

from replay_fp.boards import (
    BOARD_DATA_DIR,
    FALLBACK_ELEVATION_STEP,
    BoardGeometry,
    BoardLibrary,
)


def _payload(width: int = 3, height: int = 2, elevations: list[int] | None = None) -> dict:
    elevations = elevations if elevations is not None else [0, 1, 2, 3, 4, 0]
    centers = [[0.0, 0.0, q, r, elevations[r * width + q]] for r in range(height) for q in range(width)]
    return {
        "projection_constants": {
            "elevation_pixels": 22.0,
            "hex_world_radius": 2.0,
            "profiles": {
                "10": {
                    "name": "guild-raid-7x10",
                    "camera_y": 273.0,
                    "camera_z": -113.4,
                    "vertical_scale": 0.9608,
                }
            },
        },
        "boards": {
            "GB_Test_01": {
                "image": {"path": "images/GB_Test_01.webp"},
                "layout": {
                    "centers": centers,
                    "logical_width": width,
                    "logical_height": height,
                    "hex_width": 184.504505,
                    "projection_profile": "guild-raid-7x10",
                },
            }
        },
    }


def test_library_parses_a_board() -> None:
    board = BoardLibrary.from_payload(_payload()).get("GB_Test_01")
    assert board is not None
    assert (board.width, board.height) == (3, 2)
    assert board.elevations == (0, 1, 2, 3, 4, 0)
    assert board.profile == "guild-raid-7x10"
    assert board.image == "images/GB_Test_01.webp"


def test_elevation_indexing_is_row_major() -> None:
    """index = row * width + col. Transposing this silently ruins the terrain."""
    board = BoardLibrary.from_payload(_payload()).get("GB_Test_01")
    assert board.elevation_at(0, 0) == 0
    assert board.elevation_at(1, 0) == 1
    assert board.elevation_at(2, 0) == 2
    assert board.elevation_at(0, 1) == 3
    assert board.elevation_at(2, 1) == 0


def test_elevation_outside_the_grid_is_zero_not_an_error() -> None:
    board = BoardLibrary.from_payload(_payload()).get("GB_Test_01")
    for q, r in ((-1, 0), (0, -1), (3, 0), (0, 2), (99, 99)):
        assert board.elevation_at(q, r) == 0


def test_cells_enumerates_everything_once() -> None:
    board = BoardLibrary.from_payload(_payload()).get("GB_Test_01")
    cells = list(board.cells())
    assert len(cells) == board.width * board.height
    assert cells[0] == (0, 0, 0)
    assert cells[3] == (0, 1, 3)


def test_levels_and_flatness() -> None:
    library = BoardLibrary.from_payload(_payload())
    assert library.get("GB_Test_01").levels == (0, 1, 2, 3, 4)
    assert not library.get("GB_Test_01").is_flat

    flat = BoardLibrary.from_payload(_payload(elevations=[2] * 6)).get("GB_Test_01")
    assert flat.is_flat
    assert flat.levels == (2,)


def test_elevation_step_uses_the_camera_not_the_horizontal_scale() -> None:
    """A vertical offset does not project like a horizontal one.

    Dividing elevation_pixels by the HORIZONTAL pixel scale gives 0.477 and a
    board 2.7x too flat, where cliffs read as kerbs. The camera model gives
    ~1.294 for the 7x10 profile.
    """
    board = BoardLibrary.from_payload(_payload()).get("GB_Test_01")
    assert board.hex_world_radius == 2.0
    assert board.elevation_step == pytest.approx(1.294, abs=0.002)
    assert board.elevation_step > 1.0, "regressed to the flat horizontal-scale reading"


def test_elevation_step_falls_back_without_a_camera_profile() -> None:
    payload = _payload()
    payload["projection_constants"]["profiles"] = {}
    board = BoardLibrary.from_payload(payload).get("GB_Test_01")
    assert board.elevation_step == FALLBACK_ELEVATION_STEP


def test_elevation_step_falls_back_when_constants_are_missing() -> None:
    payload = _payload()
    payload["projection_constants"] = {}
    payload["boards"]["GB_Test_01"]["layout"].pop("hex_width")
    board = BoardLibrary.from_payload(payload).get("GB_Test_01")
    assert board.elevation_step == FALLBACK_ELEVATION_STEP


def test_boards_with_inconsistent_centre_counts_are_skipped() -> None:
    """Never guess at a layout whose own dimensions disagree with its cells."""
    payload = _payload()
    payload["boards"]["GB_Test_01"]["layout"]["logical_width"] = 5
    library = BoardLibrary.from_payload(payload)
    assert len(library) == 0
    assert library.get("GB_Test_01") is None


def test_missing_library_is_empty_not_fatal(tmp_path) -> None:
    library = BoardLibrary.load(tmp_path / "nope.json")
    assert len(library) == 0
    assert library.get("GB_Riptide_01") is None
    assert library.ids() == []


def _engine_with(tmp_path, *names: str):
    directory = tmp_path / BOARD_DATA_DIR
    directory.mkdir(parents=True)
    for name in names:
        (directory / name).write_text("{}", encoding="utf-8")
    return directory


def test_finds_the_engines_unversioned_board_files(tmp_path) -> None:
    directory = _engine_with(
        tmp_path,
        "board_visuals.json",
        "board_visuals_v1.40.json",
        "boards.json",
        "boards_v1.39_real.json",
    )
    assert BoardLibrary.find_visuals(tmp_path) == directory / "board_visuals.json"
    assert BoardLibrary.find_tiles(tmp_path) == directory / "boards.json"


def test_falls_back_to_the_newest_versioned_board_files(tmp_path) -> None:
    directory = _engine_with(
        tmp_path,
        "board_visuals_v1.39.json",
        "board_visuals_v1.40.json",
        "boards_v1.38_real.json",
        "boards_v1.39_real.json",
    )
    assert BoardLibrary.find_visuals(tmp_path) == directory / "board_visuals_v1.40.json"
    assert BoardLibrary.find_tiles(tmp_path) == directory / "boards_v1.39_real.json"


def test_no_board_files_is_none(tmp_path) -> None:
    assert BoardLibrary.find_visuals(tmp_path) is None
    assert BoardLibrary.find_tiles(tmp_path) is None


def test_library_loads_from_a_file(tmp_path) -> None:
    path = tmp_path / "board_visuals_v9.json"
    path.write_text(json.dumps(_payload()), encoding="utf-8")
    library = BoardLibrary.load(path)
    assert "GB_Test_01" in library
    assert library.source == path


def test_geometry_is_hashable_and_frozen() -> None:
    board = BoardGeometry(board_id="x", width=1, height=1, elevations=(0,))
    with pytest.raises(Exception):
        board.width = 5  # type: ignore[misc]


# --- against the real extracted data -----------------------------------------

_REAL = BoardLibrary.load()
_HAS_REAL = len(_REAL) > 0

real_only = pytest.mark.skipif(not _HAS_REAL, reason="engine board-data unavailable")


@real_only
def test_real_library_covers_the_guild_boss_boards() -> None:
    assert len(_REAL) >= 100
    for board_id in ("GB_Riptide_01", "GB_Khaine_02", "GB_Mortarion_03", "GB_Dakka_05"):
        assert board_id in _REAL, board_id


@real_only
def test_real_boards_are_internally_consistent() -> None:
    for board_id in _REAL.ids():
        board = _REAL.get(board_id)
        assert len(board.elevations) == board.width * board.height, board_id
        assert board.width > 0 and board.height > 0, board_id
        assert all(0 <= e <= 8 for e in board.elevations), board_id


@real_only
def test_real_boards_actually_have_terrain() -> None:
    """If these were all flat the whole feature would be pointless."""
    varied = [b for b in (_REAL.get(i) for i in _REAL.ids()) if not b.is_flat]
    assert len(varied) > len(_REAL) * 0.8


@real_only
def test_real_hex_radius_matches_the_renderer_default() -> None:
    board = _REAL.get("GB_Riptide_01")
    assert board.hex_world_radius == 2.0
    assert board.elevation_step == pytest.approx(1.294, abs=0.01)


@real_only
def test_camera_model_reproduces_the_published_hex_height() -> None:
    """The projection maths is checked against the file's own numbers.

    If this holds, the same camera geometry used to derive the elevation step
    is demonstrably correct rather than plausible.
    """
    import json as _json

    from replay_fp.boards import predicted_hex_height

    payload = _json.loads(_REAL.source.read_text(encoding="utf-8"))
    constants = payload["projection_constants"]
    checked = 0
    for raw in payload["boards"].values():
        layout = raw.get("layout") or {}
        predicted = predicted_hex_height(constants, layout)
        if predicted is None:
            continue
        checked += 1
        assert predicted == pytest.approx(float(layout["hex_height"]), abs=0.001)
    assert checked >= 100


@real_only
def test_boards_have_real_relief_against_a_human() -> None:
    """A 1.75m player should be dwarfed by the tall boards, not step over them."""
    reliefs = []
    for board_id in _REAL.ids():
        board = _REAL.get(board_id)
        reliefs.append((max(board.levels) - min(board.levels)) * board.elevation_step)
    assert max(reliefs) > 3.0, "no board has cliff-scale relief"


# --- artwork ----------------------------------------------------------------


def test_uv_centres_track_the_board_axes() -> None:
    """u rises with q; v FALLS with r — the artwork's y axis is inverted."""
    payload = _payload(width=3, height=3, elevations=[0] * 9)
    for index, entry in enumerate(payload["boards"]["GB_Test_01"]["layout"]["centers"]):
        row, col = divmod(index, 3)
        entry[0] = 100.0 + col * 50.0      # x rises with q
        entry[1] = 900.0 - row * 50.0      # y falls with r
    layout = payload["boards"]["GB_Test_01"]["layout"]
    layout.update({"texture_width": 1000, "texture_height": 1000, "hex_height": 100.0})

    board = BoardLibrary.from_payload(payload).get("GB_Test_01")
    assert board.uv_at(2, 0)[0] > board.uv_at(0, 0)[0]
    assert board.uv_at(0, 2)[1] < board.uv_at(0, 0)[1]


def test_uv_corners_are_sign_corrected_against_world_z() -> None:
    """Corner 1 is at +z in world, so its v offset must be NEGATIVE."""
    payload = _payload()
    payload["boards"]["GB_Test_01"]["layout"].update(
        {"texture_width": 2048, "texture_height": 2048, "hex_height": 141.777056}
    )
    board = BoardLibrary.from_payload(payload).get("GB_Test_01")
    assert len(board.uv_corners) == 6
    assert board.uv_corners[0][0] > 0        # angle 0 -> +u
    assert board.uv_corners[1][1] < 0        # angle 60 -> +z world, -v texture
    assert board.uv_corners[4][1] > 0        # angle 240 -> -z world, +v texture


def test_board_without_texture_metadata_reports_no_texture() -> None:
    payload = _payload()
    payload["boards"]["GB_Test_01"]["layout"].pop("hex_width", None)
    board = BoardLibrary.from_payload(payload).get("GB_Test_01")
    assert board.uv_corners == ()
    assert not board.has_texture


@real_only
def test_every_real_board_has_usable_texture_coordinates() -> None:
    for board_id in _REAL.ids():
        board = _REAL.get(board_id)
        assert board.has_texture, board_id
        assert len(board.uvs) == board.width * board.height, board_id
        for q, r, _ in board.cells():
            u, v = board.uv_at(q, r)
            for du, dv in board.uv_corners:
                assert 0.0 <= u + du <= 1.0, (board_id, q, r)
                assert 0.0 <= v + dv <= 1.0, (board_id, q, r)


def _artwork_extracted() -> bool:
    """The engine gitignores its board images, so a plain checkout has none."""
    if _REAL.source is None:
        return False
    return any((_REAL.source.parent / "images").rglob("*.webp"))


@pytest.mark.skipif(
    not _artwork_extracted(), reason="board images not extracted in the engine checkout"
)
def test_real_board_artwork_is_on_disk() -> None:
    for board_id in ("GB_Riptide_01", "GB_Khaine_02", "GB_Belisarius_03"):
        assert _REAL.resolve_image(_REAL.get(board_id)) is not None, board_id


# --- tile types and relief ---------------------------------------------------


def _tiles_payload(width: int = 3, height: int = 2, names=None) -> dict:
    """Logical board file shape: tiles[col][row] — outer is COLUMN."""
    names = names or [["Grass", "Trench"], ["Block", "Grass"], ["Water", "Grass"]]
    return {
        "GB_Test_01": {
            "id": "GB_Test_01",
            "width": width,
            "height": height,
            "tiles": [
                [{"tile_id": names[q][r], "elevation": 1} for r in range(height)]
                for q in range(width)
            ],
        }
    }


def test_tile_ids_are_transposed_from_column_major() -> None:
    """tiles[col][row] -> row-major. Getting this backwards transposes the board."""
    board = BoardLibrary.from_payload(_payload(), tiles=_tiles_payload()).get("GB_Test_01")
    assert board.has_tile_types
    assert board.tile_at(0, 0) == "Grass"
    assert board.tile_at(0, 1) == "Trench"
    assert board.tile_at(1, 0) == "Block"
    assert board.tile_at(2, 0) == "Water"


def test_trenches_sink_and_blocks_rise() -> None:
    """A trench is a tile TYPE at the same elevation as the grass beside it."""
    flat = _payload(elevations=[1] * 6)      # uniform height, so relief is the only variable
    board = BoardLibrary.from_payload(flat, tiles=_tiles_payload()).get("GB_Test_01")
    assert board.elevation_at(0, 1) == board.elevation_at(0, 0)
    assert board.surface_offset_at(0, 1) < 0, "trench did not sink"
    assert board.surface_offset_at(1, 0) > 0, "block did not rise"
    assert board.surface_offset_at(0, 0) == 0.0


def test_relief_scales_with_the_elevation_step() -> None:
    from replay_fp.boards import TILE_RELIEF

    board = BoardLibrary.from_payload(_payload(), tiles=_tiles_payload()).get("GB_Test_01")
    expected = TILE_RELIEF["Trench"] * board.elevation_step
    assert board.surface_offset_at(0, 1) == pytest.approx(expected, abs=0.001)


def test_mismatched_tile_grid_is_ignored_not_guessed() -> None:
    tiles = _tiles_payload()
    tiles["GB_Test_01"]["tiles"].pop()
    board = BoardLibrary.from_payload(_payload(), tiles=tiles).get("GB_Test_01")
    assert board.tile_ids == ()
    assert board.surface_offset_at(0, 1) == 0.0


def test_board_without_tile_data_still_works() -> None:
    board = BoardLibrary.from_payload(_payload()).get("GB_Test_01")
    assert not board.has_tile_types
    assert board.tile_at(0, 0) is None
    assert board.surface_offset_at(0, 0) == 0.0


@real_only
def test_real_boards_carry_tile_types() -> None:
    covered = [i for i in _REAL.ids() if _REAL.get(i).has_tile_types]
    assert len(covered) >= 100


@real_only
def test_real_tile_vocabulary_is_known() -> None:
    """An unrecognised tile silently renders flush — surface the vocabulary."""
    from replay_fp.boards import TILE_RELIEF

    seen = set()
    for board_id in _REAL.ids():
        seen.update(t for t in _REAL.get(board_id).tile_ids if t)
    assert seen, "no tile types parsed"
    assert seen <= set(TILE_RELIEF), f"unmapped tile types: {seen - set(TILE_RELIEF)}"


@real_only
def test_real_trenches_actually_sink() -> None:
    board = _REAL.get("GB_Riptide_01")
    trenches = [(q, r) for q, r, _ in board.cells() if board.tile_at(q, r) == "Trench"]
    assert trenches, "expected trenches on GB_Riptide_01"
    for q, r in trenches:
        assert board.surface_offset_at(q, r) < -0.5


@real_only
def test_tile_and_visual_extractions_agree_on_elevation() -> None:
    """The tile and visual files are extracted separately and must not diverge.

    This also proves the col-major -> row-major transposition: a wrong one would
    mismatch on nearly every cell.
    """
    import json as _json

    from replay_fp.boards import BoardLibrary as _BL

    tiles_path = _BL.find_tiles()
    if tiles_path is None:
        pytest.skip("logical board file unavailable")
    tiles = _json.loads(tiles_path.read_text(encoding="utf-8"))["boards"]

    compared = 0
    for board_id in _REAL.ids():
        board = _REAL.get(board_id)
        raw = tiles.get(board_id)
        if not raw or (raw["width"], raw["height"]) != (board.width, board.height):
            continue
        for q, r, elevation in board.cells():
            compared += 1
            assert raw["tiles"][q][r]["elevation"] == elevation, (board_id, q, r)
    assert compared > 8000
