extends Node3D

## Impact effects: what a hit looked like, from what the bundle says it was.
##
## The replay carries 764 damage rows and the board showed none of them — health
## bars moved, so you knew something had happened but never what. `hits.py`
## coalesces those rows into one figure per victim per beat; this draws them.
##
## Three parts, each answering a different question a viewer asks:
##
##   * **the number** — how much, and was it a crit or the killing blow
##   * **the flash**  — where, without having to read anything
##   * **the tracer** — who did it, which is otherwise invisible in a scrum
##
## Everything is POOLED and nothing is allocated during playback. A busy beat
## fires eight numbers at once and a replay fires seventy; building a Label3D
## and a StandardMaterial3D per hit means a frame-long stall in the middle of
## the action, which is exactly when it is least affordable.
##
## Effects are transient, and playback is a pure function of `t` that can be
## paused, scrubbed and restarted. The caller owns edge detection — this only
## knows how to start one and how to age it.

## How long each piece lives. The number outlasts the rest deliberately: it is
## the only one carrying information you have to *read*.
const NUMBER_LIFE := 1.15
const FLASH_LIFE := 0.22
const TRACER_LIFE := 0.14

## How far a number drifts up over its life, in metres.
const NUMBER_RISE := 1.3

## Pool sizes. Read off the corpus: the busiest beat resolves against 8 targets
## at once, and numbers live long enough for the next beat to overlap. Double
## that leaves headroom without holding a hundred idle nodes.
const NUMBER_POOL := 24
const FLASH_POOL := 12
const TRACER_POOL := 8

const COLOUR_NORMAL := Color(1.0, 0.94, 0.86)
const COLOUR_CRIT := Color(1.0, 0.72, 0.24)
const COLOUR_LETHAL := Color(1.0, 0.34, 0.28)

## Damage that reads as "a big hit", for scaling the number's size. Not a
## maximum — the largest in the corpus is 345k — but the point past which extra
## zeroes stop earning extra pixels, since the digits themselves already grow.
const REFERENCE_DAMAGE := 20000.0
const NUMBER_SIZE_MIN := 34
const NUMBER_SIZE_MAX := 96

var _numbers: Array[Label3D] = []
var _flashes: Array[OmniLight3D] = []
var _tracers: Array[MeshInstance3D] = []
var _live: Array = []            # [{node, age, life, kind, from, to, colour}]
var _tracer_material: StandardMaterial3D


func _ready() -> void:
	_tracer_material = StandardMaterial3D.new()
	_tracer_material.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	_tracer_material.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	_tracer_material.blend_mode = BaseMaterial3D.BLEND_MODE_ADD

	for _i in range(NUMBER_POOL):
		var label := Label3D.new()
		label.billboard = BaseMaterial3D.BILLBOARD_ENABLED
		# Numbers read THROUGH the units they belong to. A damage figure hidden
		# behind the model that just took it is worse than no figure: you see
		# the flash, look for the amount, and find nothing.
		label.no_depth_test = true
		label.outline_size = 10
		label.outline_modulate = Color(0, 0, 0, 0.85)
		label.pixel_size = 0.004
		label.visible = false
		add_child(label)
		_numbers.append(label)

	for _i in range(FLASH_POOL):
		var light := OmniLight3D.new()
		light.omni_range = 4.0
		light.shadow_enabled = false
		light.visible = false
		add_child(light)
		_flashes.append(light)

	var beam := BoxMesh.new()
	beam.size = Vector3(0.06, 0.06, 1.0)   # unit length in Z; scaled per shot
	for _i in range(TRACER_POOL):
		var instance := MeshInstance3D.new()
		instance.mesh = beam
		instance.material_override = _tracer_material
		instance.visible = false
		add_child(instance)
		_tracers.append(instance)


## Drop every live effect. For a scrub, a restart, or a change of replay —
## anything that makes the effects on screen belong to a moment that is no
## longer happening.
func reset() -> void:
	for entry in _live:
		(entry["node"] as Node3D).visible = false
	_live.clear()


## Show one hit. `at` is the victim's feet, `from` the attacker's (or `at`
## again when the bundle does not name one — a burn, a hazard, a death by
## poison all legitimately have no shooter).
func play(hit: Dictionary, at: Vector3, height: float, from: Vector3) -> void:
	var amount := int(hit.get("amount", 0))
	if amount <= 0:
		return
	var lethal := bool(hit.get("lethal", false))
	var colour := COLOUR_LETHAL if lethal else (
		COLOUR_CRIT if bool(hit.get("crit", false)) else COLOUR_NORMAL
	)
	var top := at + Vector3(0, height + 0.35, 0)

	var label := _take(_numbers) as Label3D
	if label != null:
		label.text = _format(amount)
		label.font_size = _size_for(amount)
		label.modulate = colour
		label.position = top
		_start(label, NUMBER_LIFE, "number", colour)

	var flash := _take(_flashes) as OmniLight3D
	if flash != null:
		flash.position = at + Vector3(0, height * 0.55, 0)
		flash.light_color = colour
		flash.omni_range = 3.0 + 3.0 * _weight(amount)
		_start(flash, FLASH_LIFE, "flash", colour)

	# No tracer for a hit with no attacker, and none for a unit hitting itself:
	# a zero-length beam is a degenerate `look_at` and an unreadable smear.
	if from.distance_squared_to(at) > 0.04:
		var tracer := _take(_tracers) as MeshInstance3D
		if tracer != null:
			var a := from + Vector3(0, height * 0.6, 0)
			var b := at + Vector3(0, height * 0.6, 0)
			tracer.position = (a + b) * 0.5
			tracer.look_at_from_position(tracer.position, b, Vector3.UP)
			tracer.scale = Vector3(1, 1, a.distance_to(b))
			_start(tracer, TRACER_LIFE, "tracer", colour)


func _process(delta: float) -> void:
	var index := _live.size() - 1
	while index >= 0:
		var entry: Dictionary = _live[index]
		entry["age"] = float(entry["age"]) + delta
		var phase := float(entry["age"]) / float(entry["life"])
		if phase >= 1.0:
			(entry["node"] as Node3D).visible = false
			_live.remove_at(index)
		else:
			_age(entry, phase)
		index -= 1


func _age(entry: Dictionary, phase: float) -> void:
	var colour: Color = entry["colour"]
	match str(entry["kind"]):
		"number":
			var label := entry["node"] as Label3D
			# Ease-out: it leaves fast and settles, which reads as an impact
			# rather than a balloon.
			label.position = Vector3(
				label.position.x,
				float(entry["base_y"]) + NUMBER_RISE * (1.0 - pow(1.0 - phase, 3.0)),
				label.position.z
			)
			# Hold full opacity through the first half, then fade — a number
			# that starts fading immediately is unreadable at its largest.
			var fade := clampf((phase - 0.45) / 0.55, 0.0, 1.0)
			label.modulate = Color(colour.r, colour.g, colour.b, 1.0 - fade)
			label.outline_modulate = Color(0, 0, 0, 0.85 * (1.0 - fade))
		"flash":
			var light := entry["node"] as OmniLight3D
			light.light_energy = 4.0 * (1.0 - phase) * (1.0 - phase)
		"tracer":
			var beam := entry["node"] as MeshInstance3D
			beam.transparency = phase


func _start(node: Node3D, life: float, kind: String, colour: Color) -> void:
	node.visible = true
	var entry := {
		"node": node, "age": 0.0, "life": life, "kind": kind,
		"colour": colour, "base_y": node.position.y,
	}
	_live.append(entry)
	_age(entry, 0.0)


## An idle node from a pool, or null when everything is busy.
##
## Dropping the effect is the right failure: a fight dense enough to exhaust the
## pool is already showing plenty, and stealing the oldest live node makes a
## number vanish mid-read, which looks like a bug rather than a limit.
func _take(pool: Array) -> Node3D:
	for node in pool:
		if not (node as Node3D).visible:
			return node
	return null


## Big numbers get big digits, on a log scale.
##
## Linear scaling is unusable here: the corpus spans 24 to 345,000, so anything
## proportional makes every ordinary hit invisible next to one boss crit.
func _weight(amount: int) -> float:
	return clampf(log(maxf(float(amount), 1.0)) / log(REFERENCE_DAMAGE), 0.0, 1.0)


func _size_for(amount: int) -> int:
	return int(round(lerpf(NUMBER_SIZE_MIN, NUMBER_SIZE_MAX, _weight(amount))))


## Thousands separated, because "345428" and "34542" are the same shape at a
## glance and a factor of ten apart.
func _format(amount: int) -> String:
	var digits := str(amount)
	var out := ""
	var count := 0
	for index in range(digits.length() - 1, -1, -1):
		out = digits[index] + out
		count += 1
		if count % 3 == 0 and index > 0:
			out = "," + out
	return out
