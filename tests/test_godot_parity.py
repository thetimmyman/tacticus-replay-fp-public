"""Cross-language parity: GDScript's hex->world must equal Python's.

`hex_to_world` is the only logic duplicated between the renderer and the model.
Everything else is baked into the bundle precisely so it cannot drift. This test
guards the one exception.

Skips when Godot is unavailable — it is a dev-machine check, not a hard dep.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from replay_fp.hexmap import world_from_even_q

_PROJECT = Path(__file__).resolve().parents[1] / "godot"
_FLATPAK_APP = "org.godotengine.Godot"

#: How far a clip may carry a bone from its rest position, in metres.
#:
#: Generous on purpose: Magnus is 8 m tall and a two-handed swing moves a blade
#: tip several metres, so this is a "left the model" threshold, not a "moved a
#: lot" one. The failure it exists for cleared it by a factor of three.
MAX_JOINT_TRAVEL_M = 5.0


def _godot_command() -> list[str] | None:
    """Prefer a native Godot; fall back to the Flathub app via the host."""
    native = shutil.which("godot") or shutil.which("godot4")
    if native:
        return [native]
    if shutil.which("flatpak-spawn"):
        return [
            "flatpak-spawn",
            "--host",
            "flatpak",
            "run",
            "--filesystem=home",
            _FLATPAK_APP,
        ]
    if shutil.which("flatpak"):
        return ["flatpak", "run", "--filesystem=home", _FLATPAK_APP]
    return None


def _run_parity() -> list[dict] | None:
    command = _godot_command()
    if command is None or not _PROJECT.is_dir():
        return None
    try:
        completed = subprocess.run(
            [
                *command,
                "--headless",
                "--path",
                str(_PROJECT),
                "--script",
                "res://tools/parity_check.gd",
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None

    for line in completed.stdout.splitlines():
        line = line.strip()
        if line.startswith("[") and line.endswith("]"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return None


@pytest.fixture(scope="module")
def gdscript_rows() -> list[dict]:
    rows = _run_parity()
    if not rows:
        pytest.skip("Godot unavailable — parity check is a dev-machine gate")
    return rows


def test_gdscript_hex_to_world_matches_python(gdscript_rows: list[dict]) -> None:
    assert len(gdscript_rows) > 100, "parity harness produced too few samples"
    for row in gdscript_rows:
        expected = world_from_even_q(
            row["q"],
            row["r"],
            elevation=row["e"],
            hex_size=2.0,
            elevation_step=0.5,
        )
        assert row["x"] == pytest.approx(expected.x, abs=1e-4), row
        assert row["y"] == pytest.approx(expected.y, abs=1e-4), row
        assert row["z"] == pytest.approx(expected.z, abs=1e-4), row


def test_parity_covers_negative_columns(gdscript_rows: list[dict]) -> None:
    """Even-q parity differs for negative q under floor vs truncating division."""
    assert any(row["q"] < 0 for row in gdscript_rows)
    assert any(row["r"] < 0 for row in gdscript_rows)


# --- board surface ----------------------------------------------------------


def _run_check(script: str) -> dict | None:
    """Run a headless Godot check. ``None`` means genuinely unavailable.

    A GDScript parse error must NOT come back as ``None``: that reads as
    "Godot isn't installed", the suite skips, and a broken renderer check sits
    green for weeks. Godot exits 0 on a script parse failure and prints to
    stderr, so the error text is what distinguishes the two — and a real
    failure is raised, not skipped.
    """
    command = _godot_command()
    if command is None or not _PROJECT.is_dir():
        return None
    if not (_PROJECT / "data" / "bundle.json").is_file():
        return None
    try:
        completed = subprocess.run(
            [*command, "--headless", "--path", str(_PROJECT),
             "--script", f"res://tools/{script}"],
            capture_output=True, text=True, timeout=180, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    for line in completed.stdout.splitlines():
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue

    stderr = completed.stderr or ""
    if "SCRIPT ERROR" in stderr or "Parse Error" in stderr or "Failed to load script" in stderr:
        raise AssertionError(f"{script} did not run:\n{stderr.strip()[:2000]}")
    return None


@pytest.fixture(scope="module")
def board_report() -> dict:
    report = _run_check("board_check.gd")
    if not report:
        pytest.skip("Godot or a baked bundle unavailable")
    return report


def test_every_gdscript_in_the_project_parses() -> None:
    """The main scene script is the one nothing else compiles.

    `battlefield.gd` once shipped a parse error the whole suite was blind to:
    the other headless checks preload only `playback.gd` and `unit_models.gd`,
    and `--headless --quit` never instantiates the main scene. It failed on
    launch instead, which is the worst place to find out.
    """
    report = _run_check("parse_check.gd")
    if not report:
        pytest.skip("Godot unavailable")
    assert report["failed"] == [], f"scripts failed to parse: {report['failed']}"
    # Guard the guard: if the walk stops finding files, it passes vacuously.
    assert report["checked"] >= 8, report["scripts"]


def test_renderer_loads_the_bundle_and_artwork(board_report: dict) -> None:
    assert board_report["bundle_loaded"] is True
    if not board_report.get("has_texture"):
        pytest.skip("bundle has no board artwork")
    assert board_report["texture_loaded"] is True
    assert board_report["texture_size"][0] > 0


def test_board_surface_has_a_cap_per_cell(board_report: dict) -> None:
    """Six triangles per hex, three vertices each — no cells silently dropped."""
    if not board_report.get("has_texture"):
        pytest.skip("bundle has no board artwork")
    assert board_report["surfaces"] == 1
    assert board_report["vertices"] == board_report["cells"] * 6 * 3


def test_sampled_uvs_stay_inside_the_texture(board_report: dict) -> None:
    """A UV outside [0,1] wraps and paints a tile with the wrong artwork."""
    if not board_report.get("has_texture"):
        pytest.skip("bundle has no board artwork")
    for value in board_report["uv_min"] + board_report["uv_max"]:
        assert 0.0 <= value <= 1.0, board_report


def test_terrain_actually_varies_in_height(board_report: dict) -> None:
    low, high = board_report["terrain_y_range"]
    if board_report.get("terrain_source") != "board-data":
        pytest.skip("no terrain data in this bundle")
    assert high > low, "board rendered flat despite terrain data"


# --- unit models ------------------------------------------------------------
#
# Python can check its own arithmetic but not that GDScript walks the binary
# buffer correctly. A wrong section order or stride still *loads* — it just
# renders confetti — so these assert against the counts the bake wrote.


@pytest.fixture(scope="module")
def model_report() -> dict:
    report = _run_check("model_check.gd")
    if not report:
        pytest.skip("Godot or a baked bundle unavailable")
    if not report.get("has_models"):
        pytest.skip("bundle references no models — run `replay-fp models`")
    return report


def test_every_declared_model_builds_a_mesh(model_report: dict) -> None:
    assert model_report["failures"] == []
    assert len(model_report["built"]) == model_report["declared"]


def test_model_geometry_matches_what_python_baked(model_report: dict) -> None:
    """Counts are the cheapest proof the stride is right."""
    # Read the bundle the tool actually loaded. It resolves the catalog's
    # default, which moves as the corpus changes — comparing against a
    # hardcoded bundle.json silently checks one fight's counts against another.
    relative = model_report["bundle_path"].removeprefix("res://")
    bundle = json.loads((_PROJECT / relative).read_text(encoding="utf-8"))
    entries = bundle["models"]["entries"]
    for slug, built in model_report["built"].items():
        parts = entries[slug]["parts"]
        assert built["surfaces"] == len(parts), slug
        assert built["vertices"] == sum(p["vertex_count"] for p in parts), slug
        assert built["indices"] == sum(p["index_count"] for p in parts), slug


def test_no_index_points_outside_its_own_vertex_buffer(model_report: dict) -> None:
    """An off-by-one in the section order shows up here before it shows on screen."""
    assert model_report["bad_indices"] == 0


def test_texture_coordinates_match_the_source_through_the_v_flip(model_report: dict) -> None:
    """Compare to what Python wrote, not to a guessed range.

    The tempting invariant — "V stays in [0,1], only U tiles" — is FALSE: the
    Autarch's blade and the Killa Kan's saw tile vertically too, so asserting
    it fails two models for being exactly what the artist made.

    Comparing bounds against the bake is exact, and it also pins the V flip:
    Godot's V runs opposite to Unity's, so ``v_min`` here must be ``1 - v_max``
    there. Drop the flip and this fails immediately.
    """
    relative = model_report["bundle_path"].removeprefix("res://")
    bundle = json.loads((_PROJECT / relative).read_text(encoding="utf-8"))
    entries = bundle["models"]["entries"]

    compared = 0
    for slug, built in model_report["built"].items():
        for part, observed in zip(entries[slug]["parts"], built["uv_bounds"]):
            u_min, v_min, u_max, v_max = part["uv_bounds"]
            assert observed[0] == pytest.approx(u_min, abs=1e-3), (slug, part["name"])
            assert observed[2] == pytest.approx(u_max, abs=1e-3), (slug, part["name"])
            # The flip: Godot's V is 1 - Unity's, so the bounds swap ends.
            assert observed[1] == pytest.approx(1.0 - v_max, abs=1e-3), (slug, part["name"])
            assert observed[3] == pytest.approx(1.0 - v_min, abs=1e-3), (slug, part["name"])
            compared += 1
    assert compared > 0, "no surfaces compared — the check proved nothing"


def test_models_keep_their_textures(model_report: dict) -> None:
    """A model that quietly loses its skin renders grey and looks like a bug."""
    assert model_report["surfaces_textured"] == model_report["surfaces_total"]


def test_models_stand_on_the_ground_not_above_it(model_report: dict) -> None:
    """Feet at y=0. Weapons may dip below; a whole model may not float."""
    for slug, built in model_report["built"].items():
        assert built["y_min"] <= 0.05, f"{slug} floats {built['y_min']:.2f}m above its hex"
        assert built["y_max"] > 0.4, f"{slug} is {built['y_max']:.2f}m tall — scale is wrong"


def test_units_carry_a_facing_track(model_report: dict) -> None:
    """Every unit that exists should be looking somewhere."""
    facing = model_report["facing"]
    assert facing["units_with_facing"] == facing["units_total"]
    # 11 samples per keyframe interval, so this also proves turns were baked
    # rather than every unit holding a single opening angle.
    assert facing["samples"] > facing["units_total"] * 11


def test_gdscript_never_turns_a_unit_the_long_way(model_report: dict) -> None:
    """The property the unwrapping in facing.py exists to guarantee.

    Python bakes unwrapped yaw so a plain lerp takes the short arc. If GDScript
    ever "helpfully" wraps it back into [-180,180], a turn across the seam
    becomes a 340° spin.

    Sampled *inside* each keyframe interval, a lerp never leaves the two
    endpoints it is interpolating between — a wrap does. That property holds no
    matter how densely anything is sampled, which a "no big jump between
    samples" check does not: turns take 0.22 s, so any sampling coarse enough
    to walk a 99-second replay steps clean over a whole turn.
    """
    assert model_report["facing"]["out_of_range"] == 0


def test_no_baked_turn_exceeds_a_half_circle(model_report: dict) -> None:
    """A keyframe pair more than 180° apart means unwrapping missed one."""
    assert model_report["facing"]["widest_key_step_degrees"] <= 180.01


# --- every replay, not just the default one ---------------------------------


@pytest.fixture(scope="module")
def hall_report() -> dict:
    report = _run_check("hall_check.gd")
    if not report or not report.get("hall_loaded"):
        pytest.skip("Godot unavailable or no baked catalog — run `replay-fp export-all`")
    return report


def test_every_baked_replay_loads(hall_report: dict) -> None:
    """The other checks look at one bundle and prove nothing about the rest.

    A board with a missing texture or a fight whose units all fall through to
    placeholders only surfaces when someone picks that row in the selector.
    """
    assert hall_report["failed"] == []
    assert hall_report["model_failures"] == []
    assert len(hall_report["rows"]) > 1, "a catalog of one proves nothing extra"


def test_every_replay_has_a_board_and_combatants(hall_report: dict) -> None:
    for row in hall_report["rows"]:
        assert row["cells"] > 0, row
        assert row["units"] > 0, row
        assert row["beats"] > 0, row
        assert row["duration"] > 0.0, row


def test_every_replay_resolved_its_terrain(hall_report: dict) -> None:
    """A silently flat board is the failure this whole pipeline exists to avoid."""
    for row in hall_report["rows"]:
        assert row["terrain"] == "board-data", row
        assert row["textured_board"] is True, row


def test_every_replay_builds_the_meshes_it_references(hall_report: dict) -> None:
    for row in hall_report["rows"]:
        assert row["meshes"] > 0, row
        assert row["surfaces"] >= row["meshes"], row
        assert row["modelled_units"] > 0, row


# --- skeletal animation -----------------------------------------------------


@pytest.fixture(scope="module")
def anim_report() -> dict:
    report = _run_check("anim_check.gd")
    if not report or not report.get("bundle_loaded"):
        pytest.skip("Godot unavailable or no baked bundle")
    if not any(row["bones"] for row in report["rows"]):
        pytest.skip("no skeletons baked — run `replay-fp models`")
    return report


def test_every_model_builds_its_skeleton(anim_report: dict) -> None:
    """Godot is the only thing that can say a Skeleton3D accepts a hierarchy."""
    assert anim_report["failures"] == []
    for row in anim_report["rows"]:
        assert row["bones"] > 0, row["slug"]


def test_every_skinned_surface_indexes_a_real_bone(anim_report: dict) -> None:
    """An out-of-range bone index does not error — it drags that vertex to the
    origin, which reads as a spike of geometry across the board."""
    for row in anim_report["rows"]:
        assert row["bad_bone_index"] == 0, row["slug"]
        assert row["skinned_surfaces"] > 0, row["slug"]


def test_bone_parents_always_precede_their_children(anim_report: dict) -> None:
    """Skeleton3D composes in index order and does not check.

    A child before its parent is wrong only for the bones that happen to be out
    of order, so most of the model still looks right.
    """
    for row in anim_report["rows"]:
        assert row["bad_parent"] == 0, row["slug"]


def test_posing_actually_moves_the_joints(anim_report: dict) -> None:
    """A skeleton that builds but never deforms passes every check that stops
    at "no errors" — so this one measures rotation."""
    for row in anim_report["rows"]:
        if not row["roles"]:
            continue
        assert row["moved"] > 0.02, f"{row['slug']} has clips but does not move"


def test_skeletons_are_in_the_same_space_as_their_mesh(anim_report: dict) -> None:
    """`global_rest · bind` must be the identity — that is what a bind pose is.

    This is the check that catches a skeleton in the wrong SPACE, which nothing
    else can: 59 units once shipped with skeletons a hundred times too large
    and rendered as a wall of geometry. The bake is incremental, the maths had
    changed, and every other check read the same stale index and agreed.
    """
    for row in anim_report["rows"]:
        assert row["bind_deviation"] < 1e-3, f"{row['slug']} is {row['bind_deviation']:.2e} out"


def test_a_clip_never_throws_a_joint_across_the_board(anim_report: dict) -> None:
    """Animation moves bones by limb lengths, not by map distances.

    Every unit here fits in a few metres, so a bone that travels further than
    this from its rest position is not animating, it is escaping. Weapons once
    drifted up to 14.8 m — each part had its own skeleton built from that
    renderer's bone list, and every joint the list omitted (56 of 101 on
    Trajann's sword) stayed frozen while the body swung through it. The rest
    pose was exact and the bind residual was clean the whole time; only motion
    showed it.
    """
    for row in anim_report["rows"]:
        if not row["roles"]:
            continue
        assert row["excursion"] < MAX_JOINT_TRAVEL_M, (
            f"{row['slug']} throws a bone {row['excursion']:.2f} m"
        )


def test_every_model_has_at_least_an_idle(anim_report: dict) -> None:
    for row in anim_report["rows"]:
        assert "idle" in row["roles"], row["slug"]


def test_every_beat_of_every_replay_frames_a_valid_shot(hall_report: dict) -> None:
    """`look_at_from_position` throws on a degenerate basis rather than warning.

    One bad beat in one replay takes the whole scene down mid-playback, which
    is why this aims a real camera at all 1,560 of them and confirms its −Z
    lands on the target — catching the silent variant too, where the transform
    builds fine and faces somewhere else.
    """
    for row in hall_report["rows"]:
        assert row["shot_failures"] == [], row["stem"]
        assert row["shots"] == row["beats"], row["stem"]


# --- impact effects ---------------------------------------------------------


@pytest.fixture(scope="module")
def effects_report() -> dict:
    report = _run_check("effects_check.gd")
    if not report or not report.get("replays"):
        pytest.skip("Godot unavailable or no baked bundles")
    return report


def test_every_hit_points_at_a_unit_that_exists(effects_report: dict) -> None:
    """A hit names its target and attacker by id, and an id matching no unit
    draws nothing at all — no error, no warning, just damage that never
    appears. Exactly what a rename or a resolution change would cause.
    """
    assert effects_report["failures"] == []
    for row in effects_report["replays"]:
        assert row["orphan_targets"] == 0, row["path"]
        assert row["orphan_actors"] == 0, row["path"]


def test_hits_are_in_time_order(effects_report: dict) -> None:
    """The cursor that fires effects only moves forward, so anything behind the
    high-water mark is silently never drawn."""
    for row in effects_report["replays"]:
        assert row["out_of_order"] == 0, row["path"]


def test_every_replay_actually_carries_hits(effects_report: dict) -> None:
    """A projection that quietly produces nothing looks identical, in the
    renderer, to a fight where nobody hit anybody."""
    for row in effects_report["replays"]:
        assert row["hits"] > 0, row["path"]
        assert row["damage"] > 0, row["path"]
