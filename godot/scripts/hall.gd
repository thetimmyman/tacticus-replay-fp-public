extends RefCounted

## The encounter list, read from the baked catalog.
##
## Rows are ATTEMPTS, not encounters. "Load this encounter" is ambiguous the
## moment a board has two attempts on it, and the interesting comparison in a
## raid corpus is exactly that: the same boss, two teams, different damage.
##
## Everything shown here is derived in `catalog.py` and joined to a bundle
## filename in `export.py`. This class sorts and formats; it scores nothing, so
## the numbers on screen cannot disagree with the numbers `replay-fp hall`
## prints.

var rows: Array[Dictionary] = []
var dir_name: String = "replays"
var default_stem: String = ""


func load_from(path: String) -> bool:
	if not FileAccess.file_exists(path):
		return false
	var parsed: Variant = JSON.parse_string(FileAccess.get_file_as_string(path))
	if typeof(parsed) != TYPE_DICTIONARY:
		push_error("hall: %s is not a JSON object" % path)
		return false

	var payload: Dictionary = parsed
	dir_name = str(payload.get("dir", "replays"))
	default_stem = str(payload.get("default", ""))

	for encounter_value in payload.get("encounters", []):
		var encounter: Dictionary = encounter_value
		for replay_value in encounter.get("replays", []):
			var replay: Dictionary = replay_value
			if str(replay.get("bundle", "")).is_empty():
				continue
			rows.append({
				"stem": str(replay.get("stem", "")),
				"bundle": str(replay.get("bundle", "")),
				"board": str(encounter.get("board_id", "")),
				"family": str(encounter.get("family", "")),
				"boss": str(encounter.get("boss_art", "")),
				"damage": int(replay.get("damage_dealt", 0)),
				"turns": int(replay.get("turns", 0)),
				"duration": float(replay.get("duration", 0.0)),
				"units": int(replay.get("units", 0)),
				"cleared": bool(replay.get("cleared", false)),
				"team": replay.get("team", []),
			})

	# Hardest-hitting first, so the list opens on the runs worth watching.
	rows.sort_custom(func(a, b): return int(a["damage"]) > int(b["damage"]))
	return not rows.is_empty()


func size() -> int:
	return rows.size()


func index_of_stem(stem: String) -> int:
	for i in range(rows.size()):
		if str(rows[i]["stem"]) == stem:
			return i
	return 0


func bundle_path(index: int) -> String:
	if index < 0 or index >= rows.size():
		return ""
	return "res://data/%s/%s" % [dir_name, str(rows[index]["bundle"])]


## The list as text, windowed around the cursor so a 19-row corpus (or a
## 200-row one) stays on screen.
func render(cursor: int, playing: int, window: int = 12) -> String:
	if rows.is_empty():
		return "No replays baked.\n\nRun:  replay-fp export-all"

	# Keep the cursor inside the window rather than scrolling a row at a time.
	var start := clampi(cursor - window / 2, 0, maxi(rows.size() - window, 0))
	var lines: PackedStringArray = []
	lines.append("ENCOUNTERS   %d attempts   [Up/Down] select   [Enter] load   [Tab] close" % rows.size())
	lines.append("")
	for i in range(start, mini(start + window, rows.size())):
		var row: Dictionary = rows[i]
		var mark := ">" if i == cursor else " "
		var live := "*" if i == playing else " "
		lines.append("%s%s %-22s %-24s %11s dmg  %2d turns  %5.0fs %s" % [
			mark,
			live,
			_short_boss(str(row["boss"])),
			str(row["board"]),
			_thousands(int(row["damage"])),
			int(row["turns"]),
			float(row["duration"]),
			"CLEARED" if bool(row["cleared"]) else "",
		])
	if start + window < rows.size():
		lines.append("   ... %d more" % (rows.size() - start - window))
	lines.append("")
	lines.append("* = loaded")
	var current: Dictionary = rows[cursor]
	lines.append("team: %s" % ", ".join(_strings(current.get("team", []))))
	return "\n".join(lines)


## `GuildBoss11Boss1TauRiptide` -> `TauRiptide`. The scenario prefix is the
## same on every row in a family and just pushes the name off the screen.
func _short_boss(boss: String) -> String:
	var regex := RegEx.new()
	regex.compile("^GuildBoss\\d+(?:Boss|MiniBoss|Minion|Npc|LootObj)\\d*")
	var stripped := regex.sub(boss, "")
	return stripped if not stripped.is_empty() else boss


func _strings(value: Variant) -> PackedStringArray:
	var out: PackedStringArray = []
	if value is Array:
		for item in value:
			out.append(str(item))
	return out


func _thousands(value: int) -> String:
	var text := str(value)
	var out := ""
	var count := 0
	for i in range(text.length() - 1, -1, -1):
		out = text[i] + out
		count += 1
		if count % 3 == 0 and i > 0:
			out = "," + out
	return out
