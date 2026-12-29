extends CharacterBody3D

## First-person walk. The whole point of the project: stand on the board at eye
## height while the replay happens around you, and look UP at a seven-hex boss.

const EYE_HEIGHT := 1.75
const WALK_SPEED := 6.0
const SPRINT_SPEED := 14.0
const FLY_SPEED := 12.0
const ACCELERATION := 12.0
# One elevation level is ~1.29m (7x10 boards) / ~1.16m (7x9). This clears a
# single step comfortably and NOT two — so a real cliff stays a real cliff and
# you go around it or fly (F).
const JUMP_VELOCITY := 6.0
const MOUSE_SENSITIVITY := 0.0022
const PITCH_LIMIT := deg_to_rad(89.0)

var flying: bool = false

var _camera: Camera3D
var _pitch: float = 0.0


func _ready() -> void:
	var shape := CollisionShape3D.new()
	var capsule := CapsuleShape3D.new()
	capsule.radius = 0.35
	capsule.height = EYE_HEIGHT
	shape.shape = capsule
	shape.position = Vector3(0, EYE_HEIGHT * 0.5, 0)
	add_child(shape)

	_camera = Camera3D.new()
	_camera.position = Vector3(0, EYE_HEIGHT, 0)
	_camera.fov = 75.0
	_camera.current = true
	add_child(_camera)

	# Headless validation runs have no display server to capture a mouse with.
	if DisplayServer.get_name() != "headless":
		Input.mouse_mode = Input.MOUSE_MODE_CAPTURED


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseMotion and Input.mouse_mode == Input.MOUSE_MODE_CAPTURED:
		rotate_y(-event.relative.x * MOUSE_SENSITIVITY)
		_pitch = clampf(_pitch - event.relative.y * MOUSE_SENSITIVITY, -PITCH_LIMIT, PITCH_LIMIT)
		_camera.rotation.x = _pitch
		return

	if event is InputEventKey and event.pressed and not event.echo:
		match event.keycode:
			KEY_ESCAPE:
				Input.mouse_mode = (
					Input.MOUSE_MODE_VISIBLE
					if Input.mouse_mode == Input.MOUSE_MODE_CAPTURED
					else Input.MOUSE_MODE_CAPTURED
				)
			KEY_F:
				flying = not flying
	elif event is InputEventMouseButton and event.pressed:
		if Input.mouse_mode == Input.MOUSE_MODE_VISIBLE:
			Input.mouse_mode = Input.MOUSE_MODE_CAPTURED


func _physics_process(delta: float) -> void:
	var input := Vector3.ZERO
	if Input.is_key_pressed(KEY_W):
		input.z -= 1.0
	if Input.is_key_pressed(KEY_S):
		input.z += 1.0
	if Input.is_key_pressed(KEY_A):
		input.x -= 1.0
	if Input.is_key_pressed(KEY_D):
		input.x += 1.0

	var direction := (transform.basis * input).normalized()
	var sprinting := Input.is_key_pressed(KEY_SHIFT)

	if flying:
		if Input.is_key_pressed(KEY_SPACE):
			direction.y += 1.0
		if Input.is_key_pressed(KEY_CTRL):
			direction.y -= 1.0
		var fly_speed := FLY_SPEED * (2.0 if sprinting else 1.0)
		velocity = velocity.lerp(direction.normalized() * fly_speed, ACCELERATION * delta)
		move_and_slide()
		return

	if not is_on_floor():
		velocity += get_gravity() * delta
	elif Input.is_key_pressed(KEY_SPACE):
		velocity.y = JUMP_VELOCITY

	var speed := SPRINT_SPEED if sprinting else WALK_SPEED
	var target := Vector3(direction.x * speed, velocity.y, direction.z * speed)
	velocity.x = lerpf(velocity.x, target.x, ACCELERATION * delta)
	velocity.z = lerpf(velocity.z, target.z, ACCELERATION * delta)
	move_and_slide()
