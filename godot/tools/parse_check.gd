extends SceneTree

## Loads every GDScript in the project and reports which ones failed to parse.
##
## This exists because `battlefield.gd` shipped a parse error that the whole
## test suite was blind to. The other headless checks preload only the scripts
## they use — `playback.gd`, `unit_models.gd` — and `--headless --quit` does not
## instantiate the main scene, so the one script that actually drives the game
## was the one nothing compiled. It failed on launch, in front of the user.
##
## `load()` on a broken script returns null and prints the parse error, so
## walking the tree is enough. No script is exempt: being unreachable from a
## tool is exactly what let the last one through.
##
## Run: godot --headless --path godot --script res://tools/parse_check.gd

const SCRIPT_DIRS := ["res://scripts", "res://tools"]


func _init() -> void:
	var checked: Array[String] = []
	var failed: Array[String] = []

	for directory in SCRIPT_DIRS:
		for path in _gd_files(directory):
			checked.append(path)
			# Skip ourselves: we are already loaded and running.
			if path.ends_with("parse_check.gd"):
				continue
			if load(path) == null:
				failed.append(path)

	print(JSON.stringify({
		"checked": checked.size(),
		"failed": failed,
		"scripts": checked,
	}))
	quit()


func _gd_files(directory: String) -> Array[String]:
	var out: Array[String] = []
	var dir := DirAccess.open(directory)
	if dir == null:
		return out
	dir.list_dir_begin()
	var name := dir.get_next()
	while name != "":
		var path := directory.path_join(name)
		if dir.current_is_dir():
			out.append_array(_gd_files(path))
		elif name.ends_with(".gd"):
			out.append(path)
		name = dir.get_next()
	dir.list_dir_end()
	out.sort()
	return out
