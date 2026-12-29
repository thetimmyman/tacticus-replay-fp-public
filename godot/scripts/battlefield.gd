extends Node3D

## Builds the grey-box battlefield and drives playback.
##
## Everything spatial comes from the baked bundle. Nothing is derived here.
##
## Terrain comes from the extracted game board geometry (130 boards, per-tile
## logical elevation) baked into the bundle. Without it the board is flat but
## still correct — check `terrain_source` in the HUD.

const PlaybackScript := preload("res://scripts/playback.gd")
const PlayerScript := preload("res://scripts/player.gd")
const UnitModelsScript := preload("res://scripts/unit_models.gd")
const HallScript := preload("res://scripts/hall.gd")
const EffectsScript := preload("res://scripts/effects.gd")

const BUNDLE_PATH := "res://data/bundle.json"
const HALL_PATH := "res://data/hall.json"
const DATA_DIR := "res://data"
const UNIT_HEIGHT := 1.8
const TILE_BASE_DEPTH := 1.2

## Correction between a model's own front and the yaw the timeline bakes.
##
## Zero — confirmed by looking, 2026-07-31. Both halves of the derivation were
## right and I bolted a spurious 180 on top of them:
##
##   * `mirror_symmetry` says every extracted body is mirror-symmetric in X and
##     lopsided in Z, so models face along Z (43 of 59 decisive, all agreeing).
##   * UnityPy converts handedness by negating X and reversing winding — Z is
##     untouched — so a Unity +Z-forward model is still +Z-forward here.
##
## The error was the last step. "Godot's forward is -Z" is true of cameras and
## `look_at`, and irrelevant here: `Basis(Vector3.UP, yaw)` rotates local +Z to
## `(sin yaw, cos yaw)`, and `yaw_between` is `atan2(dx, dz)` — so aligning
## local +Z with the target is already exactly what the rotation does. Nothing
## needed correcting.
##
## Kept as a named constant, and B still flips it live, because "which way is
## front" is settled by looking and this is where you would look for it.
const MODEL_YAW_OFFSET_DEG := 0.0

## Death: topple face-down over this long, then lie there.
const TOPPLE_TIME := 0.7
const TOPPLE_DEGREES := 84.0

## Acting: lean into the swing and come back. Small — this stands in for an
## attack animation, and overselling it reads worse than doing nothing.
const LUNGE_DISTANCE := 0.35

## The largest forward step still treated as PLAYBACK rather than a jump.
##
## Generous enough to survive a frame hitch or a fast-forward (] runs at 4x, so
## a 60 Hz frame advances 0.067 s), tight enough that a two-second scrub lands
## outside it. Getting this wrong in either direction is visible: too small and
## effects stop firing whenever the frame rate dips, too large and every scrub
## dumps a minute of accumulated numbers onto the board at once.
const HIT_CATCHUP := 0.5

## Seconds of idle-phase spread between units. A rank of Terminators breathing
## in perfect lockstep reads as one puppet copied, not as a squad.
const IDLE_SPREAD := 2.0

const COLOUR_PLAYER := Color(0.29, 0.56, 0.85)
const COLOUR_ENEMY := Color(0.75, 0.23, 0.19)
const COLOUR_BOSS := Color(0.88, 0.34, 0.29)
const COLOUR_DEAD := Color(0.23, 0.25, 0.29)
const COLOUR_TILE := Color(0.10, 0.11, 0.14)

var playback: PlaybackScript
var time: float = 0.0
var speed: float = 1.0
var paused: bool = false

var models: UnitModelsScript
var hall: HallScript

var _world: Node3D                   # board + units; freed and rebuilt on swap
var _player: CharacterBody3D
var _bundle_dir: String = DATA_DIR   # where the loaded bundle's artwork lives
var _hall_open: bool = false
var _cursor: int = 0                 # highlighted row in the encounter list
var _playing: int = 0                # row currently loaded
var _hall_label: Label
var _hall_panel: ColorRect
var _director_cam: Camera3D
var _shot_beat: int = -1             # beat the director is currently framing
var _nodes: Dictionary = {}          # unit_id -> MeshInstance3D
var _labels: Dictionary = {}         # unit_id -> Label3D
var _slugs: Dictionary = {}          # unit_id -> model slug ("" for grey boxes)
var _states: Dictionary = {}         # unit_id -> last applied material state
var _tops: Dictionary = {}           # unit_id -> label height above the feet
var _rigs: Dictionary = {}           # unit_id -> {skeleton, parts: [{part, instance}]}
var _effects: Node3D                 # impact numbers, flashes and tracers
var _hit_cursor: int = 0             # next hit in playback.hits_in_order()
var _hit_t: float = -1.0             # time effects have been emitted up to
var _yaw_offset: float = MODEL_YAW_OFFSET_DEG
var _hud: Label


func _ready() -> void:
	_build_environment()
	_build_hud()
	_build_director()

	# The catalog is optional: a single hand-baked bundle.json still plays, so
	# `replay-fp export` remains a complete workflow on its own.
	hall = HallScript.new()
	var have_hall := hall.load_from(HALL_PATH)
	var first := hall.bundle_path(hall.index_of_stem(hall.default_stem)) if have_hall else ""
	if first.is_empty():
		first = BUNDLE_PATH
	if have_hall:
		_playing = hall.index_of_stem(hall.default_stem)
		_cursor = _playing

	if not _load_replay(first):
		_fatal(
			"No playable bundle.\n\nRun either:\n"
			+ "  replay-fp export-all            (every replay, switchable with Tab)\n"
			+ "  replay-fp export out/REPLAY11.timeline.json"
		)


## Swap the fight without restarting.
##
## Only the board and the units are rebuilt. The environment, HUD and player
## persist — reloading the scene would drop the player back at the spawn point
## and re-create the sun on every selection, which reads as a hitch.
##
## Models are NOT reloaded: the library is keyed by slug and shared across every
## replay, so a Terminator seen in one fight is already resident for the next.
func _load_replay(path: String) -> bool:
	var next := PlaybackScript.new()
	if not next.load_from(path):
		return false
	playback = next
	_bundle_dir = path.get_base_dir()

	if models == null:
		models = UnitModelsScript.new()
	models.load_from(playback.bundle, DATA_DIR)

	if _world != null:
		_world.queue_free()
	_world = Node3D.new()
	_world.name = "World"
	add_child(_world)

	# Under `_world`, so a change of replay frees the live effects with the
	# board they were happening on.
	_effects = EffectsScript.new()
	_effects.name = "Effects"
	_world.add_child(_effects)

	_nodes.clear()
	_labels.clear()
	_slugs.clear()
	_states.clear()
	_tops.clear()
	_rigs.clear()
	_hit_cursor = 0
	_hit_t = -1.0
	time = 0.0

	_build_board()
	_build_units()
	_spawn_player()
	_apply_state(0.0)
	return true


func _fatal(message: String) -> void:
	var layer := CanvasLayer.new()
	var label := Label.new()
	label.text = message
	label.position = Vector2(24, 24)
	layer.add_child(label)
	add_child(layer)
	push_error(message)


## The broadcast camera: one locked-off shot per beat, cut between.
##
## Framing is derived in `director.py` and baked into each beat, so this does
## no composition of its own — it reads an eye and a look-at and applies them.
##
## It CUTS rather than flying. Beats average about a second, and smoothly
## interpolating between 88 of them is both nauseating and always arriving
## just after the thing you wanted to see.
func _build_director() -> void:
	_director_cam = Camera3D.new()
	_director_cam.fov = 55.0        # tighter than the walker's 75: this is a lens
	_director_cam.name = "DirectorCamera"
	add_child(_director_cam)


func _apply_shot(beat: Dictionary) -> void:
	if _director_cam == null or not _director_cam.current:
		return
	var shot: Variant = beat.get("shot")
	if typeof(shot) != TYPE_DICTIONARY:
		return
	var eye: Array = (shot as Dictionary).get("eye", [])
	var look: Array = (shot as Dictionary).get("look", [])
	if eye.size() != 3 or look.size() != 3:
		return
	var from := Vector3(float(eye[0]), float(eye[1]), float(eye[2]))
	var at := Vector3(float(look[0]), float(look[1]), float(look[2]))
	# Degenerate look-at throws rather than warning, and a shot framed on a
	# unit standing exactly at the camera is a real (if rare) outcome.
	if from.distance_squared_to(at) < 0.01:
		return
	_director_cam.look_at_from_position(from, at, Vector3.UP)


func _toggle_director(on: bool) -> void:
	if _director_cam == null:
		return
	_director_cam.current = on
	if on:
		_apply_shot(playback.beat_at(time))
	elif _player != null:
		# Hand the view back to the walker, wherever they wandered off to.
		for child in _player.get_children():
			if child is Camera3D:
				(child as Camera3D).current = true


func _build_environment() -> void:
	var sun := DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-52, -38, 0)
	sun.light_energy = 1.1
	sun.shadow_enabled = true
	add_child(sun)

	var env := WorldEnvironment.new()
	var environment := Environment.new()
	environment.background_mode = Environment.BG_SKY
	environment.sky = Sky.new()
	environment.sky.sky_material = ProceduralSkyMaterial.new()
	environment.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	environment.ambient_light_energy = 0.4
	environment.fog_enabled = true
	environment.fog_density = 0.004
	env.environment = environment
	add_child(env)


func _build_board() -> void:
	# A hexagonal prism is just a 6-segment cylinder. Godot's first vertex sits
	# at angle 0, which is the same flat-top orientation hexmap assumes.
	# Unit height, then scaled per instance so each column reaches its own
	# elevation and still meets the ground below.
	var mesh := CylinderMesh.new()
	mesh.radial_segments = 6
	mesh.top_radius = playback.hex_size * 0.94
	mesh.bottom_radius = playback.hex_size * 0.94
	mesh.height = 1.0

	var material := StandardMaterial3D.new()
	material.albedo_color = Color.WHITE
	material.roughness = 0.95
	material.vertex_color_use_as_albedo = true

	var count := playback.board_width * playback.board_height
	var tiles := MultiMeshInstance3D.new()
	tiles.multimesh = MultiMesh.new()
	tiles.multimesh.transform_format = MultiMesh.TRANSFORM_3D
	tiles.multimesh.use_colors = true
	tiles.multimesh.mesh = mesh
	tiles.multimesh.instance_count = count
	tiles.material_override = material

	var body := StaticBody3D.new()
	_world.add_child(body)

	var top_level := maxi(playback.board_levels.size(), 1)
	var index := 0
	for r in range(playback.board_height):
		for q in range(playback.board_width):
			var elevation := playback.elevation_at(q, r)
			var top := playback.hex_to_world(q, r, elevation)
			top.y += playback.surface_offset_at(q, r)
			var depth: float = top.y + TILE_BASE_DEPTH
			var centre := Vector3(top.x, top.y - depth * 0.5, top.z)

			var basis := Basis().scaled(Vector3(1.0, depth, 1.0))
			tiles.multimesh.set_instance_transform(index, Transform3D(basis, centre))
			# Lighter with height, so the terrain reads at a glance.
			var shade := 0.7 + 0.5 * (float(elevation) / float(maxi(top_level, 1)))
			tiles.multimesh.set_instance_color(index, COLOUR_TILE * shade)

			# One collider per tile: this is what you actually walk up.
			var shape := CollisionShape3D.new()
			var cylinder := CylinderShape3D.new()
			cylinder.radius = playback.hex_size * 0.94
			cylinder.height = depth
			shape.shape = cylinder
			shape.position = centre
			body.add_child(shape)
			index += 1
	_world.add_child(tiles)
	_build_board_surface()


## Textured hex caps laid over the columns.
##
## UVs arrive pre-baked and sign-corrected from Python — the artwork's y axis
## runs opposite to the board's r axis, and reasoning about that here would put
## the correction in the one place it cannot be tested.
func _build_board_surface() -> void:
	if not playback.has_texture():
		return
	# Artwork sits beside its own bundle, which is `data/replays/` for a baked
	# corpus and `data/` for a single hand-baked one. Hardcoding either breaks
	# the other silently — the board just renders untextured.
	var image_path := ProjectSettings.globalize_path(
		_bundle_dir.path_join(playback.texture_file)
	)
	var image := Image.load_from_file(image_path)
	if image == null:
		push_warning("board artwork missing at %s — rendering untextured" % image_path)
		return

	# World corner offsets, in the same order as the baked UV corners.
	var corners: Array[Vector3] = []
	for index in range(6):
		var angle := deg_to_rad(float(index) * 60.0)
		corners.append(Vector3(playback.hex_size * cos(angle), 0.0, playback.hex_size * sin(angle)))

	var surface := SurfaceTool.new()
	surface.begin(Mesh.PRIMITIVE_TRIANGLES)
	surface.set_normal(Vector3.UP)
	for r in range(playback.board_height):
		for q in range(playback.board_width):
			var centre := playback.hex_to_world(q, r, playback.elevation_at(q, r))
			centre.y += 0.012          # lift off the column to avoid z-fighting
			var uv := playback.uv_at(q, r)
			for k in range(6):
				var a: Array = playback.board_uv_corners[k]
				var bnext: Array = playback.board_uv_corners[(k + 1) % 6]
				surface.set_uv(uv)
				surface.add_vertex(centre)
				surface.set_uv(uv + Vector2(float(a[0]), float(a[1])))
				surface.add_vertex(centre + corners[k])
				surface.set_uv(uv + Vector2(float(bnext[0]), float(bnext[1])))
				surface.add_vertex(centre + corners[(k + 1) % 6])

	var material := StandardMaterial3D.new()
	material.albedo_texture = ImageTexture.create_from_image(image)
	material.roughness = 1.0
	# Winding is not worth reasoning about for a surface only seen from above.
	material.cull_mode = BaseMaterial3D.CULL_DISABLED
	material.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS

	var node := MeshInstance3D.new()
	node.mesh = surface.commit()
	node.material_override = material
	node.name = "BoardSurface"
	_world.add_child(node)


func _unit_colour(unit: Dictionary) -> Color:
	if bool(unit.get("is_boss", false)) or str(unit.get("type", "")) == "boss":
		return COLOUR_BOSS
	return COLOUR_PLAYER if str(unit.get("team", "")) == "player" else COLOUR_ENEMY


func _build_units() -> void:
	for unit in playback.units:
		var id: Variant = unit["id"]
		var art: Variant = unit.get("art")
		var slug := ""
		if typeof(art) == TYPE_DICTIONARY:
			slug = UnitModelsScript.slug_from_uri(str(art.get("model", "")))

		var node := MeshInstance3D.new()
		var top := 0.0
		var mesh: ArrayMesh = models.mesh_for(slug) if slug != "" else null
		if mesh != null:
			# Extracted models arrive in metres with their feet on y=0 and their
			# footprint centred, so they need no scaling and no seating offset.
			node.mesh = mesh
			top = float(models.entry(slug).get("height", UNIT_HEIGHT))
			_slugs[id] = slug
		else:
			node.mesh = _grey_box(unit)
			node.material_override = _grey_material(unit)
			top = (node.mesh as CapsuleMesh).height
			_slugs[id] = ""
		_rig(node, id, slug)

		node.name = str(id).validate_node_name()
		_world.add_child(node)
		_nodes[id] = node
		_tops[id] = top

		var label := Label3D.new()
		label.billboard = BaseMaterial3D.BILLBOARD_ENABLED
		label.no_depth_test = false
		label.font_size = 48
		label.pixel_size = 0.006
		label.position = Vector3(0, top + 0.55, 0)
		label.modulate = Color(0.85, 0.88, 0.95)
		node.add_child(label)
		_labels[id] = label

	for failure in models.failures():
		push_warning("unit model: %s" % failure)


## Give a unit its skeleton — ONE, shared by every skinned part.
##
## Godot skins a MeshInstance3D against a single skeleton, and the parts still
## become separate instances because a skinned instance binds its whole mesh at
## once. But they all hang off the same Skeleton3D, so a sword and the hand
## holding it are posed by the same bone. Building one skeleton per part is what
## used to let them drift metres apart (see `unit_models.gd`).
func _rig(node: MeshInstance3D, id: Variant, slug: String) -> void:
	if slug == "" or node.mesh == null:
		return
	var built: Array = models.skeleton_for(slug)
	if built.size() != 2:
		return
	var mesh := node.mesh as ArrayMesh
	var skeleton: Skeleton3D = built[0]
	var rigs: Array = []

	# Nothing to drive: leave the unit as one plain instance rather than
	# splitting it up and clearing the mesh that was drawing it.
	var skinned := 0
	for surface in range(mesh.get_surface_count()):
		if mesh.surface_get_arrays(surface)[Mesh.ARRAY_BONES] != null:
			skinned += 1
	if skinned == 0:
		skeleton.free()
		return

	for surface in range(mesh.get_surface_count()):
		var arrays: Array = mesh.surface_get_arrays(surface)
		var part_name := mesh.surface_get_name(surface)

		# One surface per instance: a skinned MeshInstance3D binds its WHOLE
		# mesh to one skeleton, so the parts have to be separated.
		var piece := ArrayMesh.new()
		piece.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
		piece.surface_set_name(0, part_name)
		piece.surface_set_material(0, mesh.surface_get_material(surface))

		var instance := MeshInstance3D.new()
		instance.mesh = piece
		# An unskinned surface still needs an instance of its own: the parent's
		# mesh is cleared below, so a part left out here simply vanishes.
		if arrays[Mesh.ARRAY_BONES] == null:
			node.add_child(instance)
		else:
			skeleton.add_child(instance)
			instance.skeleton = instance.get_path_to(skeleton)
			instance.skin = built[1]
		rigs.append({"part": part_name, "instance": instance})

	node.add_child(skeleton)
	# The original mesh is now drawn by the per-part instances; leaving it
	# visible renders every unit twice, once frozen in its bind pose.
	node.mesh = null
	_rigs[id] = {"skeleton": skeleton, "parts": rigs}


## Fallback silhouette for a unit with no extracted model.
##
## Still sized off the footprint: a boss with no art must not read as a hero,
## and this is what tells you at a glance that the art is missing rather than
## the placement being wrong.
func _grey_box(unit: Dictionary) -> CapsuleMesh:
	var art: Variant = unit.get("art")
	var scale_factor := 1.0
	if typeof(art) == TYPE_DICTIONARY:
		scale_factor = float(art.get("scale", 1.0))
	var tiles := maxi((unit.get("footprint", []) as Array).size(), 1)
	var span := 1.0 if tiles <= 1 else sqrt(float(tiles))

	var mesh := CapsuleMesh.new()
	mesh.radius = playback.hex_size * (0.42 if tiles <= 1 else span * 0.5)
	mesh.height = maxf(UNIT_HEIGHT * scale_factor * span, mesh.radius * 2.05)
	return mesh


func _grey_material(unit: Dictionary) -> StandardMaterial3D:
	var material := StandardMaterial3D.new()
	material.albedo_color = _unit_colour(unit)
	material.roughness = 0.8
	return material


func _build_hud() -> void:
	var layer := CanvasLayer.new()
	_hud = Label.new()
	_hud.position = Vector2(18, 14)
	_hud.add_theme_font_size_override("font_size", 15)
	layer.add_child(_hud)

	# The encounter list. Monospace so the columns line up; drawn over a panel
	# because a fight is still running behind it.
	var panel := ColorRect.new()
	panel.color = Color(0.04, 0.05, 0.07, 0.92)
	panel.anchor_right = 1.0
	panel.anchor_bottom = 1.0
	panel.visible = false
	layer.add_child(panel)

	_hall_label = Label.new()
	_hall_label.position = Vector2(28, 28)
	_hall_label.add_theme_font_size_override("font_size", 15)
	_hall_label.add_theme_font_override("font", ThemeDB.fallback_font)
	panel.add_child(_hall_label)
	_hall_panel = panel

	add_child(layer)


func _toggle_hall(open: bool) -> void:
	_hall_open = open
	if _hall_panel != null:
		_hall_panel.visible = open
	# Release the mouse so the list can be read without the camera swinging.
	Input.mouse_mode = Input.MOUSE_MODE_VISIBLE if open else Input.MOUSE_MODE_CAPTURED
	if open:
		_refresh_hall()


func _refresh_hall() -> void:
	if _hall_label != null and hall != null:
		_hall_label.text = hall.render(_cursor, _playing)


func _select(delta: int) -> void:
	if hall == null or hall.size() == 0:
		return
	_cursor = clampi(_cursor + delta, 0, hall.size() - 1)
	_refresh_hall()


func _load_selected() -> void:
	if hall == null or hall.size() == 0:
		return
	var path := hall.bundle_path(_cursor)
	if path.is_empty():
		return
	if _load_replay(path):
		_playing = _cursor
		_toggle_hall(false)
	else:
		push_error("could not load %s" % path)


## Place the viewer off the board edge, looking in at the fight.
##
## Reuses the existing body rather than adding one. Spawning per load would
## stack a new CharacterBody3D on every selection — each with its own camera,
## the newest winning — and the old ones would keep colliding with the board.
func _spawn_player() -> void:
	if _player == null:
		_player = CharacterBody3D.new()
		_player.set_script(PlayerScript)
		add_child(_player)

	var centre := playback.board_centre()
	var top := float(playback.board_levels.max() if playback.board_levels.size() > 0 else 0)
	_player.position = centre + Vector3(
		0,
		top * playback.elevation_step + 1.5,
		playback.hex_size * float(playback.board_height) * 0.55
	)
	_player.velocity = Vector3.ZERO
	_player.look_at_from_position(_player.position, centre + Vector3(0, 1.2, 0), Vector3.UP)


func _process(delta: float) -> void:
	if playback == null:
		return
	if not paused:
		time += delta * speed
		if time > playback.duration:
			time = 0.0    # loop
	_apply_state(time)
	_fire_hits(time)
	_update_hud()


## Play the impact effects for everything that landed since the last frame.
##
## Effects are the one part of playback that is NOT a pure function of `t`: a
## number rising off a corpse is a thing that started, not a thing that is true
## at a moment. So they fire on a CROSSING, and the cursor into the hit list is
## the state that makes that possible.
##
## A jump — scrubbing, restarting, picking another fight — re-seeks and fires
## nothing. Replaying every hit the jump skipped would empty the pools and
## carpet the board with numbers from a minute of combat that did not just
## happen; and scrubbing backwards has nothing to replay at all.
func _fire_hits(t: float) -> void:
	if _effects == null:
		return
	var hits := playback.hits_in_order()
	var stepped := t >= _hit_t and t - _hit_t <= HIT_CATCHUP
	if not stepped:
		_effects.reset()
		_hit_cursor = 0
		while _hit_cursor < hits.size() and float(hits[_hit_cursor]["t"]) <= t:
			_hit_cursor += 1
		_hit_t = t
		return

	while _hit_cursor < hits.size() and float(hits[_hit_cursor]["t"]) <= t:
		_play_hit(hits[_hit_cursor], t)
		_hit_cursor += 1
	_hit_t = t


func _play_hit(hit: Dictionary, t: float) -> void:
	var target: Node3D = _nodes.get(hit.get("target"))
	if target == null:
		return
	# The attacker's position is where the tracer starts; without one (a burn,
	# a hazard) the effect still plays, just with nothing pointing at it.
	var actor_id: Variant = hit.get("actor")
	var actor: Node3D = _nodes.get(actor_id) if actor_id != null else null
	var height := float(_tops.get(hit.get("target"), UNIT_HEIGHT))
	_effects.play(
		hit, target.position, height, actor.position if actor != null else target.position
	)


func _apply_state(t: float) -> void:
	# Most units stand still most of the time — this is turn-based combat. Light
	# up whoever is acting so the rhythm is legible instead of looking frozen.
	var beat := playback.beat_at(t)
	var actor := str(beat.get("actor", "")) if beat.has("actor") and beat["actor"] != null else ""

	# Cut only when the beat changes. Re-applying the same shot every frame
	# would be harmless but pointless, and scrubbing backwards has to re-cut.
	var beat_index := int(beat.get("i", -1))
	if beat_index != _shot_beat:
		_shot_beat = beat_index
		_apply_shot(beat)

	for unit in playback.units:
		var id: Variant = unit["id"]
		var node: MeshInstance3D = _nodes.get(id)
		if node == null:
			continue
		var alive := playback.alive_at(unit, t)
		# TRAP: `death_t` is PRESENT and null for survivors, so Dictionary.get()
		# returns null rather than the default and float(null) throws. Gate on
		# spawn instead: once a unit has appeared it stays visible as a corpse.
		node.visible = t >= float(unit.get("spawn_t", 0.0))

		var ground := playback.position_at(unit, t)
		var slug := str(_slugs.get(id, ""))
		var acting := alive and str(id) == actor
		var yaw := deg_to_rad(playback.yaw_at(unit, t) + _yaw_offset)

		# Corpses fall. A dead unit left standing reads as a live one that has
		# stopped taking turns, which is exactly the wrong thing to convey.
		var pitch := 0.0
		if not alive:
			# TRAP (again): `death_t` is PRESENT and null for survivors, so this
			# is a Variant and `:=` cannot infer it. Annotate, don't infer.
			var death: Variant = unit.get("death_t")
			if death != null:
				pitch = clampf((t - float(death)) / TOPPLE_TIME, 0.0, 1.0) * TOPPLE_DEGREES
		# Pitch about the unit's own right, AFTER the yaw, so it falls on its
		# face whichever way it was looking. The model's origin sits between
		# its feet, which is the correct pivot for going over — no lift needed.
		var basis := Basis(Vector3.UP, yaw)
		if pitch > 0.0:
			basis = basis * Basis(Vector3.RIGHT, deg_to_rad(pitch))
		node.basis = basis

		# Lean into the swing. The beat is the window the action occupies, so
		# the lunge tracks it rather than guessing a duration.
		var lunge := 0.0
		if acting and beat.has("t0") and beat.has("t1"):
			var span := float(beat["t1"]) - float(beat["t0"])
			if span > 0.0:
				var phase := clampf((t - float(beat["t0"])) / span, 0.0, 1.0)
				lunge = sin(phase * PI) * LUNGE_DISTANCE

		if slug == "":
			# A capsule's origin is its middle; a model's is between its feet.
			node.position = ground + Vector3(0, (node.mesh as CapsuleMesh).height * 0.5, 0)
		else:
			# Take "forward" FROM the basis rather than rebuilding it from yaw.
			# Two expressions of the same direction is two places to apply a
			# facing correction, and the bug is one of them getting it and the
			# other not — units lunging backwards while looking forwards.
			node.position = ground + basis * Vector3.BACK * lunge

		var state := UnitModelsScript.STATE_ACTING if acting else (
			UnitModelsScript.STATE_ALIVE if alive else UnitModelsScript.STATE_DEAD
		)
		if _states.get(id) != state:
			_states[id] = state
			_apply_look(node, id, unit, slug, state, alive, acting)
		_animate(id, slug, t, acting, alive, beat)

		var label: Label3D = _labels.get(id)
		if label != null:
			label.visible = alive
			if alive:
				var max_hp := int(unit.get("max_hp", 0))
				var hp := playback.hp_at(unit, t)
				label.text = "%s\n%d/%d" % [str(id).substr(0, 22), hp, max_hp]


## Drive a unit's skeleton from its baked clips.
##
## Clip choice follows the timeline, not a state machine: a unit acting on this
## beat plays its attack over the beat's own window, and everything else idles.
## The idle is offset per unit so a rank of Terminators does not breathe in
## lockstep, which reads as one puppet copied rather than a squad.
##
## The dead stop animating and keep their last pose while the topple carries
## them over — freezing is what a corpse does, and rag-dolling would need
## physics the replay does not describe.
func _animate(id: Variant, slug: String, t: float, acting: bool, alive: bool, beat: Dictionary) -> void:
	var rig: Variant = _rigs.get(id)
	if typeof(rig) != TYPE_DICTIONARY or slug == "":
		return
	if not alive:
		return

	var role := "idle"
	var local := t + float(hash(str(id)) % 1000) * 0.001 * IDLE_SPREAD
	if acting and not models.clip_info(slug, "attack").is_empty():
		role = "attack"
		# Track the beat, so the swing lands when the damage does.
		local = t - float(beat.get("t0", 0.0))

	var info := models.clip_info(slug, role)
	if info.is_empty():
		return
	var duration := float(info.get("duration", 1.0))
	var fps := float(info.get("fps", 30.0))
	if duration <= 0.0:
		return
	# Idle loops; an attack plays once and holds, so a slow beat does not
	# restart the swing halfway through.
	var phase := fmod(local, duration) if role == "idle" else minf(local, duration)
	if phase < 0.0:
		phase += duration

	var frames: Array = models.animation_for(slug, role)
	if not frames.is_empty():
		models.apply_pose((rig as Dictionary)["skeleton"], frames, phase, fps)


## Repaint one unit for its current state.
##
## Only called on a state *change*. Rebuilding materials every frame for every
## unit is what turns a 40-unit fight into a slideshow, and nothing here is
## time-varying.
func _apply_look(
	node: MeshInstance3D,
	id: Variant,
	unit: Dictionary,
	slug: String,
	state: String,
	alive: bool,
	acting: bool,
) -> void:
	if slug != "":
		# A rigged unit draws through its per-part instances; the node itself
		# has no mesh left, so painting IT is an out-of-bounds surface override
		# once per unit per state change — a wall of red that says nothing.
		var rig: Variant = _rigs.get(id)
		if typeof(rig) == TYPE_DICTIONARY:
			for part_value in ((rig as Dictionary)["parts"] as Array):
				var part: Dictionary = part_value
				models.apply_part_state(part["instance"], slug, str(part["part"]), state)
		else:
			models.apply_state(node, slug, state)
		return
	var material := node.material_override as StandardMaterial3D
	if material == null:
		return
	material.albedo_color = _unit_colour(unit) if alive else COLOUR_DEAD
	material.emission_enabled = acting
	if acting:
		material.emission = _unit_colour(unit)
		material.emission_energy_multiplier = 0.9


func _modelled_units() -> int:
	var total := 0
	for slug in _slugs.values():
		if str(slug) != "":
			total += 1
	return total


func _update_hud() -> void:
	var beat := playback.beat_at(time)
	_hud.text = "%s\n%s\n t %6.2f / %.2f s   turn %s   beat %s   x%.2f%s\n\n%s" % [
		playback.source,
		"%s  [%s %s%s]  models %d/%d" % [
			playback.board_id,
			playback.terrain_source,
			str(playback.board_levels),
			" textured" if playback.has_texture() else "",
			_modelled_units(),
			playback.units.size(),
		],
		time,
		playback.duration,
		str(beat.get("turn", "-")),
		str(beat.get("i", "-")),
		speed,
		"   [PAUSED]" if paused else "",
		"TAB encounters (%d) · C %s · WASD move · mouse look · Shift sprint · F fly\n"
			% [
				hall.size() if hall != null else 0,
				"WALK" if _director_cam != null and _director_cam.current else "DIRECTOR",
			]
		+ "Space pause · [ ] speed · R restart · , . scrub · B facing (%d°) · Esc mouse"
			% int(_yaw_offset),
	]


func _unhandled_input(event: InputEvent) -> void:
	if not (event is InputEventKey and event.pressed and not event.echo):
		return

	# The list owns the keyboard while it is up, or Up/Down would scrub time
	# and W would walk the player off the board behind the panel.
	if _hall_open:
		match event.keycode:
			KEY_TAB, KEY_ESCAPE:
				_toggle_hall(false)
			KEY_UP:
				_select(-1)
			KEY_DOWN:
				_select(1)
			KEY_PAGEUP:
				_select(-10)
			KEY_PAGEDOWN:
				_select(10)
			KEY_ENTER, KEY_KP_ENTER:
				_load_selected()
		return

	match event.keycode:
		KEY_TAB:
			_toggle_hall(true)
		KEY_C:
			_toggle_director(_director_cam != null and not _director_cam.current)
		KEY_SPACE:
			paused = not paused
		KEY_R:
			time = 0.0
		KEY_BRACKETLEFT:
			speed = maxf(speed * 0.5, 0.0625)
		KEY_BRACKETRIGHT:
			speed = minf(speed * 2.0, 16.0)
		KEY_COMMA:
			time = maxf(time - 2.0, 0.0)
		KEY_PERIOD:
			time = minf(time + 2.0, playback.duration)
		KEY_B:
			# The one thing about facing that measurement could not settle: are
			# they showing you their front or their back? Two seconds of
			# looking beats an afternoon of reasoning about handedness.
			_yaw_offset = fmod(_yaw_offset + 180.0, 360.0)
