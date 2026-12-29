extends SceneTree

## Headless proof that the baked skeletons and clips actually drive the mesh.
##
## Python can verify its own maths; only Godot can say whether Skeleton3D
## accepts these hierarchies, whether the Skin binds, and whether posing a
## bone moves a vertex. A skeleton that builds but never deforms looks exactly
## like a working one in every check that stops at "no errors".
##
## Run: godot --headless --path godot --script res://tools/anim_check.gd

const PlaybackScript := preload("res://scripts/playback.gd")
const UnitModelsScript := preload("res://scripts/unit_models.gd")


func _init() -> void:
	var report := {}
	var playback := PlaybackScript.new()
	report["bundle_loaded"] = playback.load_from(PlaybackScript.default_bundle_path())
	if report["bundle_loaded"]:
		var models := UnitModelsScript.new()
		models.load_from(playback.bundle, "res://data")
		var rows := []
		for slug in playback.bundle.get("models", {}).get("entries", {}).keys():
			rows.append(_check(models, str(slug)))
		report["rows"] = rows
		report["failures"] = models.failures()
	print(JSON.stringify(report))
	quit()


func _check(models, slug: String) -> Dictionary:
	var mesh: ArrayMesh = models.mesh_for(slug)
	var row := {"slug": slug, "bones": 0, "skinned_surfaces": 0,
		"roles": models.roles_for(slug), "moved": 0.0, "bad_parent": 0, "bad_bone_index": 0,
		"bind_deviation": 0.0, "excursion": 0.0}
	if mesh == null:
		return row
	var built: Array = models.skeleton_for(slug)
	if built.size() != 2:
		return row
	var skeleton: Skeleton3D = built[0]
	var skin: Skin = built[1]
	row["bones"] = skeleton.get_bone_count()

	for surface in range(mesh.get_surface_count()):
		var arrays := mesh.surface_get_arrays(surface)
		if arrays[Mesh.ARRAY_BONES] == null:
			continue
		row["skinned_surfaces"] += 1
		for b in (arrays[Mesh.ARRAY_BONES] as PackedInt32Array):
			if b < 0 or b >= skeleton.get_bone_count():
				row["bad_bone_index"] += 1

	# A parent must precede its child, or Skeleton3D silently mis-composes.
	for i in range(skeleton.get_bone_count()):
		if skeleton.get_bone_parent(i) >= i:
			row["bad_parent"] += 1

	# THE size check. `global_rest * bind` must be the identity — that is what a
	# bind pose means, and it is the one property that catches a skeleton in the
	# wrong SPACE. Composed here rather than read from the engine because `root`
	# does not exist in a SceneTree `_init`, so a skeleton parented there is
	# never in the tree.
	#
	# This exists because 59 units once shipped with skeletons a hundred times
	# too large: the bake is incremental, the maths had changed, and every other
	# check read the same stale index and agreed it was fine.
	var rest_globals := _globals(skeleton)
	for i in range(mini(skeleton.get_bone_count(), skin.get_bind_count())):
		row["bind_deviation"] = maxf(
			float(row["bind_deviation"]),
			_deviation((rest_globals[i] as Transform3D) * skin.get_bind_pose(i))
		)

	# THE animation check: how far a clip actually carries a bone from its rest
	# position, in metres. Posing has to MOVE something (a rig that builds but
	# never deforms passes everything above), and it must not move it across the
	# map. A weapon once drifted 14.8 m from the unit holding it, because each
	# part had its own skeleton and each froze a different set of joints; the
	# rest pose and the bind residual both looked perfect throughout.
	var roles: Array = models.roles_for(slug)
	if not roles.is_empty():
		var role := str(roles[0])
		var frames: Array = models.animation_for(slug, role)
		if not frames.is_empty():
			var info: Dictionary = models.clip_info(slug, role)
			var before := []
			for i in range(skeleton.get_bone_count()):
				before.append(skeleton.get_bone_pose_rotation(i))
			models.apply_pose(skeleton, frames, float(info.get("duration", 1.0)) * 0.5,
				float(info.get("fps", 30.0)))
			for i in range(skeleton.get_bone_count()):
				row["moved"] = maxf(row["moved"],
					before[i].angle_to(skeleton.get_bone_pose_rotation(i)))
			# LOCAL composition, not `get_bone_global_pose`: `root` does not
			# exist inside a SceneTree `_init`, so a skeleton parented there is
			# never in the tree and every global reads as identity.
			var posed := _globals(skeleton, true)
			for i in range(skeleton.get_bone_count()):
				row["excursion"] = maxf(row["excursion"], (
					(posed[i] as Transform3D).origin - (rest_globals[i] as Transform3D).origin
				).length())
	skeleton.free()
	return row


## Each bone's transform composed down the hierarchy, from rest or from pose.
func _globals(skeleton: Skeleton3D, posed: bool = false) -> Array:
	var out: Array = []
	for i in range(skeleton.get_bone_count()):
		var local := skeleton.get_bone_pose(i) if posed else skeleton.get_bone_rest(i)
		var parent := skeleton.get_bone_parent(i)
		out.append(local if parent < 0 else (out[parent] as Transform3D) * local)
	return out


## Worst element-wise departure of a transform from the identity.
func _deviation(t: Transform3D) -> float:
	var worst := t.origin.length()
	for c in range(3):
		for r in range(3):
			worst = maxf(worst, absf(t.basis[c][r] - (1.0 if c == r else 0.0)))
	return worst
