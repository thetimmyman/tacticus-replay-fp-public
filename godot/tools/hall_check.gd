extends SceneTree

## Loads EVERY baked replay, not just the one that happens to be default.
##
## The other checks look at a single bundle. That is enough to prove the format
## works and nothing about the other eighteen fights: a board with a missing
## texture, a replay whose units all fell through to placeholders, a corpse
## with no death time. Those only show up when someone picks that row in the
## selector, which is the worst moment to find out.
##
## Every model mesh is built too, because the meshes a fight needs differ per
## fight — a Riptide bundle never touches Magnus.
##
## Run: godot --headless --path godot --script res://tools/hall_check.gd

const PlaybackScript := preload("res://scripts/playback.gd")
const UnitModelsScript := preload("res://scripts/unit_models.gd")
const HallScript := preload("res://scripts/hall.gd")


func _init() -> void:
	var report := {}
	var hall := HallScript.new()
	report["hall_loaded"] = hall.load_from("res://data/hall.json")

	if report["hall_loaded"]:
		var rows := []
		var failed := []
		var models := UnitModelsScript.new()
		for index in range(hall.size()):
			var path := hall.bundle_path(index)
			var playback := PlaybackScript.new()
			if not playback.load_from(path):
				failed.append(path)
				continue
			models.load_from(playback.bundle, "res://data")

			var meshes := 0
			var surfaces := 0
			for slug in playback.bundle.get("models", {}).get("entries", {}).keys():
				var mesh: ArrayMesh = models.mesh_for(str(slug))
				if mesh != null:
					meshes += 1
					surfaces += mesh.get_surface_count()

			var textured := 0
			for unit in playback.units:
				var art: Variant = unit.get("art")
				if typeof(art) == TYPE_DICTIONARY and not bool(art.get("is_placeholder", true)):
					textured += 1

			var shots := _shot_report(playback)
			rows.append({
				"shots": shots["ok"],
				"shot_failures": shots["failures"],
				"stem": str(hall.rows[index]["stem"]),
				"board": playback.board_id,
				"cells": playback.board_width * playback.board_height,
				"units": playback.units.size(),
				"modelled_units": textured,
				"meshes": meshes,
				"surfaces": surfaces,
				"beats": playback.beats.size(),
				"duration": playback.duration,
				"terrain": playback.terrain_source,
				"textured_board": playback.has_texture(),
			})
		report["rows"] = rows
		report["failed"] = failed
		report["model_failures"] = models.failures()

	print(JSON.stringify(report))
	quit()


## Aim a real camera at every baked shot and confirm it points where told.
##
## Python computes an eye and a look-at; only Godot can say whether
## `look_at_from_position` accepts them. It throws on a degenerate basis — eye
## on the target, or an up vector parallel to the view — rather than warning,
## and one bad beat in one replay would take the whole scene down mid-playback.
##
## Checking the resulting -Z axis really points at the target also catches the
## silent version: a transform that builds fine and faces somewhere else.
func _shot_report(playback) -> Dictionary:
	# NOT added to the tree, and `transform` rather than `global_transform`:
	# `root` does not exist yet inside a SceneTree `_init`, so a node parented
	# there is never inside the tree and `global_transform` returns identity
	# with an error. That reads as "every shot aims 0.6 off" — a convincing
	# wall of failures produced entirely by the check.
	var camera := Camera3D.new()
	var ok := 0
	var failures := []
	for beat in playback.beats:
		var shot: Variant = beat.get("shot")
		if typeof(shot) != TYPE_DICTIONARY:
			failures.append({"beat": beat.get("i"), "why": "no shot"})
			continue
		var eye: Array = (shot as Dictionary).get("eye", [])
		var look: Array = (shot as Dictionary).get("look", [])
		if eye.size() != 3 or look.size() != 3:
			failures.append({"beat": beat.get("i"), "why": "malformed"})
			continue
		var from := Vector3(float(eye[0]), float(eye[1]), float(eye[2]))
		var at := Vector3(float(look[0]), float(look[1]), float(look[2]))
		camera.look_at_from_position(from, at, Vector3.UP)

		# A camera looks down its own -Z.
		var facing := -camera.transform.basis.z
		var wanted := (at - from).normalized()
		if facing.dot(wanted) < 0.999:
			failures.append({
				"beat": beat.get("i"),
				"why": "aimed %.3f off" % facing.dot(wanted),
			})
			continue
		ok += 1
	camera.queue_free()
	return {"ok": ok, "failures": failures}
