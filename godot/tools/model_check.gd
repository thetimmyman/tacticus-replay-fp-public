extends SceneTree

## Headless proof that the baked unit models actually load and build.
##
## The Python side can verify its own arithmetic, but not that GDScript walks
## the binary buffer correctly — an off-by-one in the section order produces a
## mesh that loads without error and renders as confetti. This rebuilds every
## model the bundle references and reports what came out, for Python to assert
## against the counts it wrote.
##
## Run: godot --headless --path godot --script res://tools/model_check.gd

const PlaybackScript := preload("res://scripts/playback.gd")
const UnitModelsScript := preload("res://scripts/unit_models.gd")


func _init() -> void:
	var report := {}
	var playback := PlaybackScript.new()
	# Report WHICH bundle, so Python compares against the same one. The default
	# moves with the catalog, and a test reading a different file quietly
	# compares one fight's counts against another's.
	var bundle_path := PlaybackScript.default_bundle_path()
	report["bundle_path"] = bundle_path
	report["bundle_loaded"] = playback.load_from(bundle_path)

	if report["bundle_loaded"]:
		var models := UnitModelsScript.new()
		models.load_from(playback.bundle, "res://data")
		report["has_models"] = models.has_models()
		report["declared"] = models.count()

		var built := {}
		var bad_index := 0
		var uv_min := Vector2(99.0, 99.0)
		var uv_max := Vector2(-99.0, -99.0)
		for slug in playback.bundle.get("models", {}).get("entries", {}).keys():
			var mesh: ArrayMesh = models.mesh_for(str(slug))
			if mesh == null:
				continue
			var vertices := 0
			var indices := 0
			var low := 1e9
			var high := -1e9
			var surface_uvs := []
			for surface in range(mesh.get_surface_count()):
				var arrays := mesh.surface_get_arrays(surface)
				var points: PackedVector3Array = arrays[Mesh.ARRAY_VERTEX]
				var uvs: PackedVector2Array = arrays[Mesh.ARRAY_TEX_UV]
				var tri: PackedInt32Array = arrays[Mesh.ARRAY_INDEX]
				vertices += points.size()
				indices += tri.size()
				for p in points:
					low = minf(low, p.y)
					high = maxf(high, p.y)
				# UV bounds are REPORTED, not judged.
				#
				# The obvious invariant — "V stays inside [0,1], only U tiles"
				# — is FALSE. It holds for 116 of 118 parts, and the Autarch's
				# blade and the Killa Kan's saw tile vertically too. Asserting
				# it would fail two models for being exactly what the artist
				# made. Python knows what it wrote into the buffer, so it
				# compares against that instead of against a guessed range,
				# which is both exact and confirms the V flip landed.
				var surface_min := Vector2(99.0, 99.0)
				var surface_max := Vector2(-99.0, -99.0)
				for uv in uvs:
					uv_min = uv_min.min(uv)
					uv_max = uv_max.max(uv)
					surface_min = surface_min.min(uv)
					surface_max = surface_max.max(uv)
				surface_uvs.append([surface_min.x, surface_min.y, surface_max.x, surface_max.y])
				for i in tri:
					if i < 0 or i >= points.size():
						bad_index += 1
			built[str(slug)] = {
				"uv_bounds": surface_uvs,
				"surfaces": mesh.get_surface_count(),
				"vertices": vertices,
				"indices": indices,
				"y_min": low,
				"y_max": high,
			}
		report["built"] = built
		report["uv_min"] = [uv_min.x, uv_min.y]
		report["uv_max"] = [uv_max.x, uv_max.y]
		report["bad_indices"] = bad_index
		report["failures"] = models.failures()

		# Materials: a textured model that silently loses its texture is the
		# single most likely quiet failure, so count them explicitly.
		var textured := 0
		var surfaces := 0
		for slug in built.keys():
			var mesh: ArrayMesh = models.mesh_for(str(slug))
			for surface in range(mesh.get_surface_count()):
				surfaces += 1
				if mesh.surface_get_material(surface) != null:
					textured += 1
		report["surfaces_total"] = surfaces
		report["surfaces_textured"] = textured
		report["facing"] = _facing_report(playback)

	print(JSON.stringify(report))
	quit()


## Facing must be sampled the way the renderer samples it, not re-derived.
##
## Python bakes UNWRAPPED yaw so a plain lerp always turns the short way. That
## only holds if GDScript lerps raw — a well-meant wrapf() here would silently
## reintroduce the 340-degree spin, once per fight, somewhere nobody looks.
##
## Checking "no big jump between samples" does NOT catch that: turns take
## 0.22s, so any sampling coarse enough to walk a 99-second replay steps clean
## over a whole turn and reports a legitimate 136-degree jump. Instead this
## samples INSIDE each keyframe interval and asserts the path stays between
## that interval's two endpoints. A lerp has that property; a wrap does not,
## and it holds regardless of how densely anything is sampled.
func _facing_report(playback) -> Dictionary:
	var with_facing := 0
	var out_of_range := 0
	var widest_key_step := 0.0
	var samples := 0
	for unit in playback.units:
		var keys: Array = unit.get("facing", [])
		if keys.size() < 2:
			if keys.size() == 1:
				with_facing += 1
			continue
		with_facing += 1
		for index in range(1, keys.size()):
			var a: Array = keys[index - 1]
			var b: Array = keys[index]
			var t0 := float(a[0])
			var t1 := float(b[0])
			var low := minf(float(a[1]), float(b[1]))
			var high := maxf(float(a[1]), float(b[1]))
			widest_key_step = maxf(widest_key_step, high - low)
			for step in range(11):
				var t: float = t0 + (t1 - t0) * (float(step) / 10.0)
				var yaw: float = playback.yaw_at(unit, t)
				samples += 1
				if yaw < low - 0.01 or yaw > high + 0.01:
					out_of_range += 1
	return {
		"units_with_facing": with_facing,
		"units_total": playback.units.size(),
		"out_of_range": out_of_range,
		"widest_key_step_degrees": widest_key_step,
		"samples": samples,
	}
