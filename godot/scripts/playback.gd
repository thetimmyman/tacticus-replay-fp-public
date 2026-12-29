extends RefCounted

## Referenced via `preload()` rather than a global `class_name`: the class
## registry is not populated on a cold first import, and a parse failure there
## cascades into "cannot infer type" on every downstream variable.

## Reads a baked playback bundle and samples it.
##
## This file deliberately contains NO derivation. Beat grouping, the position
## cursor and respawn relocation all happen in the tested Python model; the
## bundle arrives with movement already expressed as segments. All that is left
## here is binary search and lerp — which is why this is short and why it cannot
## drift from the Python.

const SQRT3 := 1.7320508075688772

var duration: float = 0.0
var board_id: String = ""
var board_width: int = 0
var board_height: int = 0
var hex_size: float = 2.0
var elevation_step: float = 0.5
var board_elevations: Array = []
var board_levels: Array = []
var terrain_source: String = "none"
var board_surface_offsets: Array = []
var board_tile_ids: Array = []
var board_uvs: Array = []
var board_uv_corners: Array = []
var texture_file: String = ""
var units: Array = []
var beats: Array = []
var source: String = ""
## The whole parsed bundle, for sections this class does not project (models).
var bundle: Dictionary = {}
var _hits: Array = []


## Which bundle to open when nobody said.
##
## `export-all` writes per-replay bundles under `data/replays/` plus a catalog;
## `export` writes a single `data/bundle.json`. Both are complete workflows, so
## every entry point — the game and each headless check — has to agree on the
## order. Defined once here rather than three times slightly differently.
static func default_bundle_path() -> String:
	var hall_path := "res://data/hall.json"
	if FileAccess.file_exists(hall_path):
		var parsed: Variant = JSON.parse_string(FileAccess.get_file_as_string(hall_path))
		if typeof(parsed) == TYPE_DICTIONARY:
			var payload: Dictionary = parsed
			var stem := str(payload.get("default", ""))
			var dir_name := str(payload.get("dir", "replays"))
			for encounter_value in payload.get("encounters", []):
				for replay_value in (encounter_value as Dictionary).get("replays", []):
					var replay: Dictionary = replay_value
					if str(replay.get("stem", "")) == stem:
						return "res://data/%s/%s" % [dir_name, str(replay.get("bundle", ""))]
	return "res://data/bundle.json"


## Populate from a baked bundle. Returns false if it is missing or malformed.
func load_from(path: String) -> bool:
	if not FileAccess.file_exists(path):
		push_error("playback: no bundle at %s" % path)
		return false
	var text := FileAccess.get_file_as_string(path)
	var parsed: Variant = JSON.parse_string(text)
	if typeof(parsed) != TYPE_DICTIONARY:
		push_error("playback: bundle at %s is not a JSON object" % path)
		return false

	bundle = parsed
	source = str(parsed.get("source", ""))
	duration = float(parsed.get("duration", 0.0))
	var board: Dictionary = parsed.get("board", {})
	board_id = str(board.get("id", ""))
	board_width = int(board.get("width", 0))
	board_height = int(board.get("height", 0))
	board_elevations = board.get("elevations", [])
	board_levels = board.get("levels", [])
	terrain_source = str(board.get("terrain_source", "none"))
	board_uvs = board.get("uvs", [])
	board_surface_offsets = board.get("surface_offsets", [])
	board_tile_ids = board.get("tile_ids", [])
	board_uv_corners = board.get("uv_corners", [])
	var texture: Variant = board.get("texture")
	if typeof(texture) == TYPE_DICTIONARY:
		texture_file = str(texture.get("file", ""))
	var hex: Dictionary = parsed.get("hex", {})
	hex_size = float(hex.get("size", 2.0))
	elevation_step = float(hex.get("elevation_step", 0.5))
	units = parsed.get("units", [])
	beats = parsed.get("beats", [])
	return true


## Board coordinate -> world position.
##
## MUST match replay_fp.hexmap: even-q offset -> axial -> flat-top, Y-up.
## Even-q shifts EVEN columns. Getting that backwards yields a board that looks
## plausible and is off by one row on every other column.
func hex_to_world(q: int, r: int, elevation: int = 0) -> Vector3:
	var q_ax := q
	var r_ax := r - (q + (q & 1)) / 2
	return Vector3(
		hex_size * 1.5 * float(q_ax),
		float(elevation) * elevation_step,
		hex_size * SQRT3 * (float(r_ax) + float(q_ax) / 2.0)
	)


## Logical elevation of a cell, or 0 outside the grid / with no terrain data.
func elevation_at(q: int, r: int) -> int:
	if board_elevations.is_empty():
		return 0
	if q < 0 or r < 0 or q >= board_width or r >= board_height:
		return 0
	return int(board_elevations[r * board_width + q])


## Units stand ON the terrain, so a move across a slope lerps its height too.
func _hex_vec(raw: Variant) -> Vector3:
	if typeof(raw) != TYPE_DICTIONARY:
		return Vector3.ZERO
	var q := int(raw.get("q", 0))
	var r := int(raw.get("r", 0))
	var world := hex_to_world(q, r, elevation_at(q, r))
	world.y += surface_offset_at(q, r)
	return world


## Index of the last move segment starting at or before `t`, or -1.
func _segment_index(moves: Array, t: float) -> int:
	var low := 0
	var high := moves.size()
	while low < high:
		var mid := (low + high) / 2
		if float(moves[mid]["t0"]) <= t:
			low = mid + 1
		else:
			high = mid
	return low - 1


## World position of a unit at time `t`.
##
## A "spawn" segment is zero-duration: the unit POPS there. Interpolating one
## would make a respawned NPC glide across the board from wherever it died.
func position_at(unit: Dictionary, t: float) -> Vector3:
	var moves: Array = unit.get("moves", [])
	if moves.is_empty():
		return _hex_vec(unit.get("origin"))

	var index := _segment_index(moves, t)
	if index < 0:
		var origin: Variant = unit.get("origin")
		return _hex_vec(origin) if origin != null else _hex_vec(moves[0]["from"])

	var segment: Dictionary = moves[index]
	var to := _hex_vec(segment["to"])
	var t1 := float(segment["t1"])
	var t0 := float(segment["t0"])
	if t >= t1 or t1 <= t0 or str(segment.get("kind", "move")) == "spawn":
		return to
	return _hex_vec(segment["from"]).lerp(to, (t - t0) / (t1 - t0))


## Facing in degrees at time `t`, lerped between baked keyframes.
##
## The baked angles are deliberately NOT normalised to [-180,180] — Python
## unwraps them so a straight lerp always turns the short way. Do not "fix"
## them here with wrapf(): that reintroduces the 340-degree spin it prevents.
func yaw_at(unit: Dictionary, t: float) -> float:
	var keys: Array = unit.get("facing", [])
	if keys.is_empty():
		return 0.0
	var first: Array = keys[0]
	if t <= float(first[0]):
		return float(first[1])
	var last: Array = keys[keys.size() - 1]
	if t >= float(last[0]):
		return float(last[1])

	var low := 0
	var high := keys.size() - 1
	while low + 1 < high:
		var mid := (low + high) / 2
		if float((keys[mid] as Array)[0]) <= t:
			low = mid
		else:
			high = mid
	var a: Array = keys[low]
	var b: Array = keys[high]
	var span := float(b[0]) - float(a[0])
	if span <= 0.0:
		return float(b[1])
	return lerpf(float(a[1]), float(b[1]), (t - float(a[0])) / span)


func hp_at(unit: Dictionary, t: float) -> int:
	var points: Array = unit.get("hp", [])
	var max_hp := int(unit.get("max_hp", 0))
	if points.is_empty():
		return max_hp
	var last := max_hp
	for point in points:
		if float(point[0]) > t:
			break
		last = int(point[1])
	return last


func alive_at(unit: Dictionary, t: float) -> bool:
	if t < float(unit.get("spawn_t", 0.0)):
		return false
	var death: Variant = unit.get("death_t")
	return death == null or t < float(death)


## Every hit in the replay, flattened and time-sorted, each tagged with the
## beat that produced it so the renderer can find the attacker.
##
## Flattened at load rather than searched per frame: effects fire on a time
## CROSSING, so the question every frame is "what landed since last frame",
## which is a cursor into a sorted list and not a scan of 78 beats.
func hits_in_order() -> Array:
	if not _hits.is_empty() or beats.is_empty():
		return _hits
	for beat in beats:
		for hit in (beat as Dictionary).get("hits", []):
			var entry: Dictionary = (hit as Dictionary).duplicate()
			entry["actor"] = (beat as Dictionary).get("actor")
			_hits.append(entry)
	_hits.sort_custom(func(a, b): return float(a["t"]) < float(b["t"]))
	return _hits


## The beat covering `t` — a shot list entry, for a future director camera.
func beat_at(t: float) -> Dictionary:
	var found := {}
	for beat in beats:
		if float(beat["t0"]) <= t:
			found = beat
		else:
			break
	return found


## Vertical offset for a cell's surface, in world units.
##
## Trenches and water sink, blocks rise. The game stores those as tile TYPES at
## the same elevation as their neighbours, so this is what makes a trench read
## as a trench instead of flush grass.
func surface_offset_at(q: int, r: int) -> float:
	if board_surface_offsets.is_empty():
		return 0.0
	if q < 0 or r < 0 or q >= board_width or r >= board_height:
		return 0.0
	return float(board_surface_offsets[r * board_width + q])


func tile_at(q: int, r: int) -> String:
	if board_tile_ids.is_empty():
		return ""
	if q < 0 or r < 0 or q >= board_width or r >= board_height:
		return ""
	return str(board_tile_ids[r * board_width + q])


## Surface height a unit stands on, including tile relief.
func surface_y(q: int, r: int) -> float:
	return hex_to_world(q, r, elevation_at(q, r)).y + surface_offset_at(q, r)


## UV centre of a cell, or (0,0) when the board carries no artwork.
func uv_at(q: int, r: int) -> Vector2:
	if board_uvs.is_empty() or q < 0 or r < 0 or q >= board_width or r >= board_height:
		return Vector2.ZERO
	var uv: Array = board_uvs[r * board_width + q]
	return Vector2(float(uv[0]), float(uv[1]))


func has_texture() -> bool:
	return not texture_file.is_empty() and not board_uvs.is_empty() \
		and board_uv_corners.size() == 6


## Centre of the board in world space, for placing the player and the sun.
func board_centre() -> Vector3:
	if board_width <= 0 or board_height <= 0:
		return Vector3.ZERO
	var a := hex_to_world(0, 0)
	var b := hex_to_world(board_width - 1, board_height - 1)
	return (a + b) * 0.5
