"""Mesh extraction: the parts that run without the game build.

Every trap documented in :mod:`replay_fp.unitmesh` has a test here, written
against the shapes the shipped data actually takes — the Grot's four heads, the
Biovore's misspelt mesh, Trajann's dismembered skeleton spaces.
"""

from __future__ import annotations

import pytest

from replay_fp.unitmesh import (
    CM_TO_M,
    SKELETON_SCALE_BAND,
    Geometry,
    Part,
    UnitModel,
    albedo_texture,
    ground,
    is_held,
    match_material,
    mirror_symmetry,
    model_index_entry,
    pack_parts,
    parse_obj,
    select_parts,
    skeleton_extent,
    unpack_parts,
    variant_family,
)

# --------------------------------------------------------------------------
# OBJ parsing
# --------------------------------------------------------------------------

_TRIANGLE = """
g test
v 0 0 0
v 100 0 0
v 0 200 0
vt 0 0
vt 1 0
vt 0 1
vn 0 1 0
vn 0 1 0
vn 0 1 0
f 1/1/1 2/2/2 3/3/3
"""


def test_a_triangle_round_trips_with_its_attributes() -> None:
    geometry = parse_obj(_TRIANGLE)
    assert geometry.vertex_count == 3
    assert geometry.triangle_count == 1
    assert geometry.positions[3:6] == (100.0, 0.0, 0.0)
    assert geometry.uvs[2:4] == (1.0, 0.0)
    assert geometry.normals[0:3] == (0.0, 1.0, 0.0)


def test_corners_sharing_a_triple_are_interned_once() -> None:
    """Two faces over four corners must not emit six vertices."""
    quad = _TRIANGLE + "v 100 200 0\nvt 1 1\nvn 0 1 0\nf 2/2/2 4/4/4 3/3/3\n"
    geometry = parse_obj(quad)
    assert geometry.vertex_count == 4
    assert geometry.triangle_count == 2


def test_a_uv_seam_splits_a_shared_position_into_two_vertices() -> None:
    """Same position, different texcoord, is genuinely two renderer vertices."""
    seam = _TRIANGLE + "vt 0.5 0.5\nf 1/4/1 2/2/2 3/3/3\n"
    geometry = parse_obj(seam)
    assert geometry.vertex_count == 4
    assert geometry.triangle_count == 2


def test_polygons_are_fanned_into_triangles() -> None:
    quad = """
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
f 1 2 3 4
"""
    assert parse_obj(quad).triangle_count == 2


def test_negative_indices_are_relative_to_the_end() -> None:
    """OBJ allows them; the format is the contract, not the current exporter."""
    relative = """
v 0 0 0
v 1 0 0
v 0 1 0
f -3 -2 -1
"""
    geometry = parse_obj(relative)
    assert geometry.triangle_count == 1
    assert geometry.indices == (0, 1, 2)


def test_empty_input_is_empty_geometry_not_an_error() -> None:
    geometry = parse_obj("")
    assert geometry.vertex_count == 0
    assert geometry.bounds() == ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))


# --------------------------------------------------------------------------
# variant families — the Grot's four heads
# --------------------------------------------------------------------------


def test_variant_family_strips_numbers_into_a_rank() -> None:
    family, numbers = variant_family("orkss_grot_01_low_body02head03_mesh")
    assert family == "orkss/grot/low/bodyhead/mesh"
    assert numbers == (1, 2, 3)


def test_only_one_member_of_each_variant_family_is_rendered() -> None:
    """Render them all and the Grot grows four heads and two bodies."""
    names = [
        "orkss_grot_01_low_body01_mesh",
        "orkss_grot_01_low_body02_mesh",
        "orkss_grot_01_low_body01head01_mesh",
        "orkss_grot_01_low_body01head04_mesh",
        "orkss_grot_01_low_body02head02_mesh",
        "orkss_grot_01_low_lootcrate_01_mesh",
    ]
    chosen = select_parts(names)
    assert chosen == [
        "orkss_grot_01_low_body01_mesh",
        "orkss_grot_01_low_body01head01_mesh",
        "orkss_grot_01_low_lootcrate_01_mesh",
    ]


def test_part_selection_does_not_depend_on_input_order() -> None:
    names = ["a_body02_mesh", "a_body01_mesh", "a_weapon_mesh"]
    assert select_parts(names) == select_parts(list(reversed(names)))


def test_distinct_parts_are_all_kept() -> None:
    """Body and weapon are pieces, not alternatives."""
    names = ["custo_trajann_01_mid_mesh", "custo_trajann_01_mid_weapon_mesh"]
    assert select_parts(names) == sorted(names)


# --------------------------------------------------------------------------
# material matching — the shipped names do not line up
# --------------------------------------------------------------------------


def test_the_ordinary_case_is_an_exact_name_match() -> None:
    materials = ["adept_canoness_01_mid_mat", "adept_canoness_01_mid_weapon_mat", "Lit"]
    assert match_material("adept_canoness_01_mid_mesh", materials) == "adept_canoness_01_mid_mat"


def test_a_misspelt_mesh_still_finds_its_material() -> None:
    """The Biovore ships as `tyran_biovre` — one missing letter, in the game."""
    materials = ["tyran_biovore_01_mid_mat", "tyran_biovore_01_mid_weapon_mat", "Lit"]
    assert match_material("tyran_biovre_01_mid_mesh", materials) == "tyran_biovore_01_mid_mat"
    assert (
        match_material("tyran_biovre_mid_01_weapon_mesh", materials)
        == "tyran_biovore_01_mid_weapon_mat"
    )


def test_a_pluralised_mesh_prefers_the_weapon_material() -> None:
    """Magnus' meshes say `_weapons_`; his materials say `_weapon_`."""
    materials = ["guild_magnus_01_mid_mat", "guild_magnus_01_mid_weapon_mat", "Lit"]
    assert (
        match_material("guild_magnus_01_mid_weapons_mesh", materials)
        == "guild_magnus_01_mid_weapon_mat"
    )


def test_unity_shared_materials_are_never_chosen() -> None:
    """Every skinned renderer here points at "Lit", which carries no art."""
    assert match_material("anything_mesh", ["Lit"]) is None
    assert match_material("anything_mesh", []) is None


def test_albedo_falls_back_from_the_custom_slot_to_unitys() -> None:
    """Mid-detail models use `basecolorTex`; the low LOD uses `_MainTex`."""
    assert albedo_texture({"basecolorTex": "a", "_MainTex": "b"}) == "a"
    assert albedo_texture({"_MainTex": "b", "nmsTex": "n"}) == "b"
    assert albedo_texture({"nmsTex": "n"}) is None


# --------------------------------------------------------------------------
# grounding — rejoining skeleton spaces and standing the model up
# --------------------------------------------------------------------------


def box(low: float, high: float, half_width: float = 50.0) -> Geometry:
    """A unit-ish box spanning [low, high] in Y, in authored centimetres."""
    positions = []
    for y in (low, high):
        for x in (-half_width, half_width):
            for z in (-half_width, half_width):
                positions.extend((x, y, z))
    count = len(positions) // 3
    return Geometry(
        positions=tuple(positions),
        normals=tuple([0.0, 1.0, 0.0] * count),
        uvs=tuple([0.0, 0.0] * count),
        indices=tuple(range(count // 3 * 3)),
    )


def test_a_simple_model_stands_on_the_origin_in_metres() -> None:
    result = ground([("body_mesh", box(0.0, 180.0), None, (0.0, 0.0, 0.0))])
    (_, low, _), (_, high, _) = result.parts[0].geometry.bounds()
    assert low == pytest.approx(0.0)
    assert high == pytest.approx(1.8)
    assert result.height == pytest.approx(1.8)


def test_the_renderer_offset_rejoins_parts_authored_apart() -> None:
    """Trajann's body sits 4.87 m under his spear until the offset is undone.

    Ignore it and the model comes apart across the map.
    """
    result = ground(
        [
            # body authored low, with its transform holding the offset
            ("t_mesh", box(-495.0, -154.0), None, (0.0, -487.4, 0.0)),
            ("t_weapon_mesh", box(-9.0, 366.0), None, (0.0, 0.0, 0.0)),
        ]
    )
    body = next(p for p in result.parts if p.name == "t_mesh")
    weapon = next(p for p in result.parts if p.name == "t_weapon_mesh")
    assert body.geometry.bounds()[0][1] == pytest.approx(0.0, abs=0.01)
    # The spear ends up above the body, not 4.9 m under the floor.
    assert weapon.geometry.bounds()[1][1] > body.geometry.bounds()[1][1]


def test_a_weapon_below_the_feet_does_not_lift_the_model() -> None:
    """A Poxwalker's cleaver hangs 24 cm below his boots.

    Ground on the combined box and the whole model floats that far up.
    """
    result = ground(
        [
            ("pox_mesh", box(0.0, 288.0), None, (0.0, 0.0, 0.0)),
            ("pox_weapon_mesh", box(-24.0, 24.0), None, (0.0, 0.0, 0.0)),
        ]
    )
    body = next(p for p in result.parts if p.name == "pox_mesh")
    assert body.geometry.bounds()[0][1] == pytest.approx(0.0)
    assert result.height == pytest.approx(2.88)


def test_a_raised_weapon_is_not_counted_as_standing_height() -> None:
    result = ground(
        [
            ("c_mesh", box(0.0, 300.0), None, (0.0, 0.0, 0.0)),
            ("c_weapon_mesh", box(50.0, 800.0), None, (0.0, 0.0, 0.0)),
        ]
    )
    assert result.height == pytest.approx(3.0)
    assert result.extent_height == pytest.approx(8.0)


def test_the_footprint_is_centred_on_the_body() -> None:
    result = ground([("body_mesh", box(0.0, 180.0, half_width=75.0), None, (0.0, 0.0, 0.0))])
    (min_x, _, min_z), (max_x, _, max_z) = result.parts[0].geometry.bounds()
    assert min_x == pytest.approx(-max_x)
    assert min_z == pytest.approx(-max_z)
    assert result.radius == pytest.approx(0.75)


def test_a_part_in_an_unrecovered_space_is_dropped_and_named() -> None:
    """Better a missing pauldron than one floating 50 m over the board."""
    result = ground(
        [
            ("body_mesh", box(0.0, 180.0), None, (0.0, 0.0, 0.0)),
            ("stray_mesh", box(5000.0, 5100.0), None, (0.0, 0.0, 0.0)),
        ]
    )
    assert [p.name for p in result.parts] == ["body_mesh"]
    assert result.incoherent == ["stray_mesh"]


def test_grounding_nothing_is_empty_rather_than_an_error() -> None:
    result = ground([])
    assert result.parts == []
    assert result.height == 0.0


def test_held_parts_are_recognised_by_name() -> None:
    assert is_held("guild_magnus_01_mid_weapons_mesh")
    assert is_held("x_mid_weapon_mesh")
    assert not is_held("x_mid_mesh")
    # Substring, not token: a "weaponsmith" body is not a held weapon.
    assert not is_held("x_weaponsmith_mesh")


def test_centimetre_scale_is_applied_exactly_once() -> None:
    result = ground([("m", box(0.0, 100.0), None, (0.0, 0.0, 0.0))], scale=CM_TO_M)
    assert result.height == pytest.approx(1.0)


# --------------------------------------------------------------------------
# binary bake
# --------------------------------------------------------------------------


def test_packed_parts_round_trip_through_the_index_layout() -> None:
    """The renderer walks this buffer using only the counts in the index."""
    parts = [
        Part("a_mesh", box(0.0, 100.0), "tex_a"),
        Part("a_weapon_mesh", box(20.0, 300.0), "tex_b"),
    ]
    model = UnitModel("slug", tuple(parts), height=1.0, radius=0.5)
    layout = model_index_entry(model, mesh_file="slug.mesh")["parts"]
    restored = unpack_parts(pack_parts(parts), layout)

    assert len(restored) == 2
    for original, copy in zip(parts, restored):
        assert copy.positions == pytest.approx(original.geometry.positions)
        assert copy.uvs == pytest.approx(original.geometry.uvs)
        assert copy.indices == original.geometry.indices


def test_a_foreign_buffer_is_rejected_rather_than_misread() -> None:
    with pytest.raises(ValueError):
        unpack_parts(b"not a mesh at all", [])


# --------------------------------------------------------------------------
# which way the model faces
# --------------------------------------------------------------------------


def _humanoid(depth: float, width: float) -> Geometry:
    """A block that is mirror-symmetric in X and lopsided in Z.

    Stands in for a character: shoulders match left-to-right, but a face and a
    backpack do not mirror each other.
    """
    positions: list[float] = []
    for y in range(0, 180, 6):
        for x in (-width, -width / 2, 0.0, width / 2, width):
            # A nose: geometry ahead of centre with nothing matching behind it.
            for z in (-depth, 0.0, depth, depth * 1.6):
                positions.extend((x, float(y), z))
    count = len(positions) // 3
    return Geometry(
        positions=tuple(positions),
        normals=tuple([0.0, 1.0, 0.0] * count),
        uvs=tuple([0.0, 0.0] * count),
        indices=tuple(range(count - count % 3)),
    )


def test_a_character_reads_as_symmetric_left_to_right() -> None:
    """The axis it faces along is the one it is NOT symmetric about."""
    sym_x, sym_z = mirror_symmetry(_humanoid(depth=30.0, width=50.0))
    assert sym_x > sym_z


def test_symmetry_of_empty_geometry_is_zero_not_a_crash() -> None:
    assert mirror_symmetry(Geometry((), (), (), ())) == (0.0, 0.0)


def test_a_decisive_measurement_names_the_axis() -> None:
    body = Part("body_mesh", _humanoid(depth=30.0, width=50.0), None)
    clear_z = UnitModel("slug", (body,), height=1.8, radius=0.5, symmetry=(0.9, 0.3))
    assert clear_z.forward_axis == "z"
    assert clear_z.facing_measured

    # Swapping the scores must swap the answer, or it is a constant wearing a
    # measurement's clothes.
    clear_x = UnitModel("slug", (body,), height=1.8, radius=0.5, symmetry=(0.2, 0.9))
    assert clear_x.forward_axis == "x"
    assert clear_x.facing_measured


def test_a_close_call_abstains_instead_of_backing_the_minority() -> None:
    """A 0.05 difference is evidence of nothing, not evidence for X.

    Six real models lean that way — capes, dynamic poses, multi-limbed robots —
    and every one is inside the noise band. Turning them 90° would be a coin
    flip rendered as a fact.
    """
    body = Part("body_mesh", _humanoid(depth=30.0, width=50.0), None)
    ambiguous = UnitModel("slug", (body,), height=1.8, radius=0.5, symmetry=(0.42, 0.47))
    assert not ambiguous.facing_measured
    assert ambiguous.forward_axis == "z"


def test_the_index_entry_states_every_count_the_reader_needs() -> None:
    model = UnitModel("slug", (Part("a", box(0.0, 100.0), "t"),), height=1.0, radius=0.5)
    entry = model_index_entry(model, mesh_file="slug.mesh")
    part = entry["parts"][0]
    assert part["vertex_count"] == 8
    assert part["index_count"] == 6
    assert part["texture"] == "t"
    assert entry["file"] == "slug.mesh"


# --- skeleton scale ---------------------------------------------------------


def _bar(*offsets: float):
    """A straight chain of bones, spaced along Y."""
    from replay_fp.skinning import build_skeleton

    locals_ = [((0.0, o, 0.0), (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0)) for o in offsets]
    skeleton, _ = build_skeleton(
        locals_, [i - 1 for i in range(len(offsets))], [], list(range(len(offsets))),
        [f"b{i}" for i in range(len(offsets))],
    )
    return skeleton


def test_skeleton_extent_measures_the_box_the_bones_sit_in() -> None:
    assert skeleton_extent(_bar(0.0, 1.0, 1.0)) == pytest.approx(2.0)


def test_skeleton_extent_ignores_bones_nothing_is_skinned_to() -> None:
    """A renderer's own transform is a transform and therefore a bone, and it
    is authored somewhere arbitrary — Trajann's is 487 units from his rig.
    Counting it reads as a skeleton 131x too big for its mesh."""
    assert skeleton_extent(_bar(0.0, 1.0, 486.0), used=[0, 1]) == pytest.approx(1.0)


def test_the_scale_band_rejects_a_skeleton_a_hundredth_of_its_model() -> None:
    """The failure this exists for: the 0.01 that converts centimetres to
    metres sits on the bone chain AND on the renderers, so applying it to both
    left every joint pivoting a hundred times too close to the origin. Nothing
    looked wrong at rest — derived bind poses are exact at any size."""
    low, high = SKELETON_SCALE_BAND
    assert not low <= 0.01 <= high
    assert low <= 1.0 <= high
    # A bone cloud stops short of the skin, so it always measures a little
    # small; the band has to tolerate that without tolerating a factor of 100.
    assert low <= 0.5 <= high
