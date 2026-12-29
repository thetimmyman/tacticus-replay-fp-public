extends SceneTree

## Headless proof that the board surface actually builds.
##
## A clean `--quit` only shows nothing crashed. This asserts the real path: the
## bundle parses, the artwork decodes, and the hex-cap mesh comes out with the
## geometry the board implies. Emits JSON for Python to check.
##
## Run: godot --headless --path godot --script res://tools/board_check.gd

const PlaybackScript := preload("res://scripts/playback.gd")


func _init() -> void:
	var report := {}
	var playback := PlaybackScript.new()
	report["bundle_loaded"] = playback.load_from(PlaybackScript.default_bundle_path())

	if report["bundle_loaded"]:
		report["board_id"] = playback.board_id
		report["cells"] = playback.board_width * playback.board_height
		report["terrain_source"] = playback.terrain_source
		report["has_texture"] = playback.has_texture()
		report["texture_file"] = playback.texture_file

		var bundle_dir := PlaybackScript.default_bundle_path().get_base_dir()
		var image_path := ProjectSettings.globalize_path(bundle_dir.path_join(playback.texture_file))
		var image := Image.load_from_file(image_path)
		report["texture_loaded"] = image != null
		if image != null:
			report["texture_size"] = [image.get_width(), image.get_height()]

		# Rebuild the cap surface exactly as battlefield.gd does.
		var corners: Array[Vector3] = []
		for index in range(6):
			var angle := deg_to_rad(float(index) * 60.0)
			corners.append(
				Vector3(playback.hex_size * cos(angle), 0.0, playback.hex_size * sin(angle))
			)

		var surface := SurfaceTool.new()
		surface.begin(Mesh.PRIMITIVE_TRIANGLES)
		surface.set_normal(Vector3.UP)
		var uv_min := Vector2(99.0, 99.0)
		var uv_max := Vector2(-99.0, -99.0)
		var y_min := 1e9
		var y_max := -1e9

		for r in range(playback.board_height):
			for q in range(playback.board_width):
				var centre := playback.hex_to_world(q, r, playback.elevation_at(q, r))
				centre.y += playback.surface_offset_at(q, r)
				y_min = minf(y_min, centre.y)
				y_max = maxf(y_max, centre.y)
				var uv := playback.uv_at(q, r)
				for k in range(6):
					var a: Array = playback.board_uv_corners[k]
					var b: Array = playback.board_uv_corners[(k + 1) % 6]
					var uv_a := uv + Vector2(float(a[0]), float(a[1]))
					var uv_b := uv + Vector2(float(b[0]), float(b[1]))
					for point in [uv, uv_a, uv_b]:
						uv_min = uv_min.min(point)
						uv_max = uv_max.max(point)
					surface.set_uv(uv)
					surface.add_vertex(centre)
					surface.set_uv(uv_a)
					surface.add_vertex(centre + corners[k])
					surface.set_uv(uv_b)
					surface.add_vertex(centre + corners[(k + 1) % 6])

		var mesh := surface.commit()
		report["surfaces"] = mesh.get_surface_count()
		if mesh.get_surface_count() > 0:
			report["vertices"] = mesh.surface_get_arrays(0)[Mesh.ARRAY_VERTEX].size()
		report["uv_min"] = [uv_min.x, uv_min.y]
		report["uv_max"] = [uv_max.x, uv_max.y]
		report["terrain_y_range"] = [y_min, y_max]
		report["has_tile_types"] = not playback.board_tile_ids.is_empty()
		var sunk := 0
		var raised := 0
		for r2 in range(playback.board_height):
			for q2 in range(playback.board_width):
				var off := playback.surface_offset_at(q2, r2)
				if off < -0.01:
					sunk += 1
				elif off > 0.01:
					raised += 1
		report["sunken_cells"] = sunk
		report["raised_cells"] = raised

	print(JSON.stringify(report))
	quit()
