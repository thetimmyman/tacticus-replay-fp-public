extends SceneTree

## Headless proof that every hit in every replay can actually be drawn.
##
## The Python side proves the numbers are right. What it cannot see is whether
## they point at anything: a hit names a target and an actor by id, and an id
## that matches no unit in the bundle draws nothing at all. That failure is
## silent — no error, no warning, just a fight where some damage never appears —
## and it is exactly what a rename or a resolution change would cause.
##
## Run: godot --headless --path godot --script res://tools/effects_check.gd

const PlaybackScript := preload("res://scripts/playback.gd")
const HallScript := preload("res://scripts/hall.gd")


func _init() -> void:
	var report := {"replays": [], "failures": []}
	var hall := HallScript.new()
	var paths: Array = []
	if hall.load_from("res://data/hall.json"):
		for i in range(hall.size()):
			paths.append(hall.bundle_path(i))
	else:
		paths.append(PlaybackScript.default_bundle_path())

	for path in paths:
		var playback := PlaybackScript.new()
		if not playback.load_from(str(path)):
			report["failures"].append("cannot load %s" % path)
			continue
		report["replays"].append(_check(playback, str(path), report["failures"]))
	print(JSON.stringify(report))
	quit()


func _check(playback, path: String, failures: Array) -> Dictionary:
	var ids := {}
	for unit in playback.units:
		ids[str(unit["id"])] = true

	var hits: Array = playback.hits_in_order()
	var row := {
		"path": path.get_file(), "hits": hits.size(), "damage": 0,
		"orphan_targets": 0, "orphan_actors": 0, "out_of_order": 0, "self_hits": 0,
	}
	var previous := -1.0
	for hit_value in hits:
		var hit: Dictionary = hit_value
		row["damage"] = int(row["damage"]) + int(hit.get("amount", 0))
		var t := float(hit.get("t", 0.0))
		# The cursor that fires effects only ever moves forward, so an unsorted
		# list silently drops everything behind the high-water mark.
		if t < previous:
			row["out_of_order"] = int(row["out_of_order"]) + 1
		previous = t

		if not ids.has(str(hit.get("target", ""))):
			row["orphan_targets"] = int(row["orphan_targets"]) + 1
			failures.append("%s: hit on unknown unit %s" % [path.get_file(), hit.get("target")])
		var actor: Variant = hit.get("actor")
		if actor != null and not ids.has(str(actor)):
			row["orphan_actors"] = int(row["orphan_actors"]) + 1
			failures.append("%s: hit BY unknown unit %s" % [path.get_file(), actor])
		elif actor != null and str(actor) == str(hit.get("target", "")):
			row["self_hits"] = int(row["self_hits"]) + 1

		# Every hit must fall inside the replay, or the cursor passes it before
		# playback starts and it never fires.
		if t < 0.0 or t > playback.duration:
			failures.append("%s: hit at %.2fs outside 0..%.2f" % [
				path.get_file(), t, playback.duration
			])
	return row
