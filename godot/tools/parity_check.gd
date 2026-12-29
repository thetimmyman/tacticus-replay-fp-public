extends SceneTree

## Emits GDScript's hex->world results as JSON so Python can diff them against
## `replay_fp.hexmap`.
##
## `hex_to_world` is the ONE piece of logic that exists in both languages. If it
## drifts, the board looks plausible and every unit stands on the wrong tile —
## the most expensive possible bug to notice late. So it is checked, not trusted.
##
## Run: godot --headless --path godot --script res://tools/parity_check.gd

const PlaybackScript := preload("res://scripts/playback.gd")


func _init() -> void:
	var playback := PlaybackScript.new()
	playback.hex_size = 2.0
	playback.elevation_step = 0.5

	var rows: Array = []
	for q in range(-3, 10):
		for r in range(-3, 14):
			for elevation in [0, 3]:
				var world: Vector3 = playback.hex_to_world(q, r, elevation)
				rows.append({
					"q": q,
					"r": r,
					"e": elevation,
					"x": world.x,
					"y": world.y,
					"z": world.z,
				})
	print(JSON.stringify(rows))
	quit()
