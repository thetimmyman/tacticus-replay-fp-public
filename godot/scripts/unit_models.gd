extends RefCounted

## Loads baked unit models into renderable meshes.
##
## The buffer format is deliberately dull: per part, positions (3 float32 per
## vertex), normals (3), UVs (2), then int32 indices — sequentially, no padding,
## no per-part header. Every count lives in the bundle's `models.entries`, so
## reading is a straight run of `get_buffer()` calls with nothing to interpret
## and nothing to get subtly wrong. See `src/replay_fp/unitmesh.py`.
##
## Meshes and textures are cached by slug because the corpus shares models
## heavily — three guild-raid identities are the same Terminator — and loading
## a 2K texture per instance is the difference between a smooth scene and a
## stutter on spawn.

const MAGIC := "TRFPMESH"
const HEADER_SIZE := 12          # 8-byte magic + uint32 version

var _root: String = ""
var _entries: Dictionary = {}    # slug -> entry from the bundle
var _meshes: Dictionary = {}     # slug -> ArrayMesh
var _textures: Dictionary = {}   # texture path -> ImageTexture (null when absent)
var _materials: Dictionary = {}  # "path|state" -> StandardMaterial3D
var _animations: Dictionary = {}  # "slug|role" -> frames
var _failures: Array[String] = []


func load_from(bundle: Dictionary, data_dir: String) -> void:
	var section: Variant = bundle.get("models")
	if typeof(section) != TYPE_DICTIONARY:
		return
	var dir_name: Variant = section.get("dir")
	if dir_name == null:
		return
	_root = data_dir.path_join(str(dir_name))
	var entries: Variant = section.get("entries")
	if typeof(entries) == TYPE_DICTIONARY:
		_entries = entries


func has_models() -> bool:
	return not _entries.is_empty()


func count() -> int:
	return _entries.size()


func failures() -> Array[String]:
	return _failures


## The slug named by an `art.model` value, or "" when it is not a model URI.
static func slug_from_uri(model_uri: String) -> String:
	if model_uri.begins_with("model://"):
		return model_uri.substr(8)
	return ""


func entry(slug: String) -> Dictionary:
	var value: Variant = _entries.get(slug)
	return value if typeof(value) == TYPE_DICTIONARY else {}


## Build (or return the cached) mesh for one slug. Null when unavailable.
func mesh_for(slug: String) -> ArrayMesh:
	if _meshes.has(slug):
		return _meshes[slug]
	var info := entry(slug)
	if info.is_empty():
		return null

	var path := _root.path_join(str(info.get("file", "")))
	var file := FileAccess.open(path, FileAccess.READ)
	if file == null:
		_failures.append("%s: cannot open %s" % [slug, path])
		return null
	if file.get_buffer(MAGIC.length()).get_string_from_ascii() != MAGIC:
		_failures.append("%s: not a replay-fp mesh buffer" % slug)
		return null
	file.seek(HEADER_SIZE)

	var mesh := ArrayMesh.new()
	for part_value in info.get("parts", []):
		var part: Dictionary = part_value
		var vertices := int(part.get("vertex_count", 0))
		var indices := int(part.get("index_count", 0))
		if vertices <= 0 or indices <= 0:
			continue

		var arrays := []
		arrays.resize(Mesh.ARRAY_MAX)
		arrays[Mesh.ARRAY_VERTEX] = _vec3s(file, vertices)
		arrays[Mesh.ARRAY_NORMAL] = _vec3s(file, vertices)
		arrays[Mesh.ARRAY_TEX_UV] = _vec2s(file, vertices)
		arrays[Mesh.ARRAY_INDEX] = file.get_buffer(indices * 4).to_int32_array()
		# Skin data trails its part in the buffer, so it must be consumed here
		# even when unused — skipping it desynchronises every later part.
		if bool(part.get("skinned", false)):
			arrays[Mesh.ARRAY_BONES] = file.get_buffer(vertices * 4 * 4).to_int32_array()
			arrays[Mesh.ARRAY_WEIGHTS] = file.get_buffer(vertices * 4 * 4).to_float32_array()
		mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)

		var surface := mesh.get_surface_count() - 1
		mesh.surface_set_name(surface, str(part.get("name", "")))
		var material := material_for(slug, part.get("texture"), STATE_ALIVE)
		if material != null:
			mesh.surface_set_material(surface, material)

	if mesh.get_surface_count() == 0:
		_failures.append("%s: no surfaces built" % slug)
		return null
	_meshes[slug] = mesh
	return mesh


## --- skeletons and animation ------------------------------------------------
##
## ONE Skeleton3D per unit, shared by every part. A body and the weapon it holds
## are separate renderers with separate bone lists in the source data (88 and 41
## on the Captain), and this used to build one skeleton per part to match. That
## was the defect: each list omits joints the clips animate — 56 of them on
## Trajann's weapon — so each part froze a different subset and the parts drifted
## apart. His sword ended up 4.87 m from his hand.
##
## The bake now emits the whole transform hierarchy once and indexes every
## part's weights into it, so the parts cannot disagree.
##
## Bone poses are baked samples, not curves — the renderer does one array
## lookup and a lerp, with no curve evaluation and no per-bone key search.


## Build the Skeleton3D for one unit, returning it and the Skin that binds a
## mesh to it. Empty when the unit is not rigged.
func skeleton_for(slug: String) -> Array:
	var bones: Variant = entry(slug).get("skeleton")
	if typeof(bones) != TYPE_ARRAY or (bones as Array).is_empty():
		return []

	var skeleton := Skeleton3D.new()
	var skin := Skin.new()
	for index in range((bones as Array).size()):
		var bone: Dictionary = (bones as Array)[index]
		skeleton.add_bone(str(bone.get("name", "bone_%d" % index)))
		var parent := int(bone.get("parent", -1))
		if parent >= 0:
			skeleton.set_bone_parent(index, parent)
		var rest: Array = bone.get("rest", [])
		if rest.size() == 10:
			skeleton.set_bone_rest(index, _trs(rest))
		skin.add_bind(index, _matrix(bone.get("bind", [])))
	skeleton.reset_bone_poses()
	return [skeleton, skin]


## `[position, rotation(xyzw), scale]` -> Transform3D.
func _trs(v: Array) -> Transform3D:
	var rotation := Quaternion(float(v[3]), float(v[4]), float(v[5]), float(v[6]))
	var basis := Basis(rotation).scaled(Vector3(float(v[7]), float(v[8]), float(v[9])))
	return Transform3D(basis, Vector3(float(v[0]), float(v[1]), float(v[2])))


## Row-major 4x4 -> Transform3D.
##
## Godot's Basis is built from COLUMN vectors while the baked matrix is stored
## row-major, so the indices interleave. Reading it row-wise instead transposes
## every bind pose, which mirrors the model along its own diagonal — it still
## looks like a model, which is what makes it hard to spot.
func _matrix(m: Array) -> Transform3D:
	if m.size() != 16:
		return Transform3D.IDENTITY
	return Transform3D(
		Basis(
			Vector3(float(m[0]), float(m[4]), float(m[8])),
			Vector3(float(m[1]), float(m[5]), float(m[9])),
			Vector3(float(m[2]), float(m[6]), float(m[10])),
		),
		Vector3(float(m[3]), float(m[7]), float(m[11])),
	)


## Load one clip's sampled poses. Cached; empty when absent.
func animation_for(slug: String, role: String) -> Array:
	var key := "%s|%s" % [slug, role]
	if _animations.has(key):
		return _animations[key]

	var result: Array = []
	var animation: Variant = entry(slug).get("animation")
	if typeof(animation) == TYPE_DICTIONARY:
		var clip: Variant = (animation as Dictionary).get("clips", {}).get(role)
		if typeof(clip) == TYPE_DICTIONARY:
			result = _read_frames(
				_root.path_join(str((animation as Dictionary).get("file", ""))),
				int((clip as Dictionary).get("offset", 0)),
				int((clip as Dictionary).get("frames", 0)),
				int((clip as Dictionary).get("bones", 0)),
			)
	_animations[key] = result
	return result


## Frames of `bones` poses each, as flat float arrays: 10 floats per bone.
func _read_frames(path: String, offset: int, frames: int, bones: int) -> Array:
	if frames <= 0 or bones <= 0:
		return []
	var file := FileAccess.open(path, FileAccess.READ)
	if file == null:
		_failures.append("animation missing at %s" % path)
		return []
	file.seek(offset)
	var out: Array = []
	for _i in range(frames):
		out.append(file.get_buffer(bones * 10 * 4).to_float32_array())
	return out


## Pose a skeleton from a baked clip, lerping between the two nearest frames.
func apply_pose(skeleton: Skeleton3D, frames: Array, t: float, fps: float) -> void:
	if frames.is_empty():
		return
	var position := clampf(t * fps, 0.0, float(frames.size() - 1))
	var index := int(position)
	var blend := position - float(index)
	var a: PackedFloat32Array = frames[index]
	var b: PackedFloat32Array = frames[mini(index + 1, frames.size() - 1)]

	var count := mini(skeleton.get_bone_count(), a.size() / 10)
	for bone in range(count):
		var o := bone * 10
		skeleton.set_bone_pose_position(bone, Vector3(
			lerpf(a[o], b[o], blend), lerpf(a[o+1], b[o+1], blend), lerpf(a[o+2], b[o+2], blend)))
		# Quaternions must SLERP: a component-wise lerp of a rotation shortens
		# the quaternion and the joint visibly slows through the middle of
		# every turn.
		var qa := Quaternion(a[o+3], a[o+4], a[o+5], a[o+6])
		var qb := Quaternion(b[o+3], b[o+4], b[o+5], b[o+6])
		skeleton.set_bone_pose_rotation(bone, qa.slerp(qb, blend))
		skeleton.set_bone_pose_scale(bone, Vector3(
			lerpf(a[o+7], b[o+7], blend), lerpf(a[o+8], b[o+8], blend),
			lerpf(a[o+9], b[o+9], blend)))


func clip_info(slug: String, role: String) -> Dictionary:
	var animation: Variant = entry(slug).get("animation")
	if typeof(animation) != TYPE_DICTIONARY:
		return {}
	var clip: Variant = (animation as Dictionary).get("clips", {}).get(role)
	return clip if typeof(clip) == TYPE_DICTIONARY else {}


func roles_for(slug: String) -> Array:
	var animation: Variant = entry(slug).get("animation")
	if typeof(animation) != TYPE_DICTIONARY:
		return []
	return ((animation as Dictionary).get("clips", {}) as Dictionary).keys()


func _vec3s(file: FileAccess, count_: int) -> PackedVector3Array:
	var flat := file.get_buffer(count_ * 12).to_float32_array()
	var out := PackedVector3Array()
	out.resize(count_)
	for i in range(count_):
		out[i] = Vector3(flat[i * 3], flat[i * 3 + 1], flat[i * 3 + 2])
	return out


func _vec2s(file: FileAccess, count_: int) -> PackedVector2Array:
	var flat := file.get_buffer(count_ * 8).to_float32_array()
	var out := PackedVector2Array()
	out.resize(count_)
	for i in range(count_):
		# Unity's V axis runs opposite to Godot's, so the sign flips here. The
		# board surface needed the same correction; this is the model's copy.
		out[i] = Vector2(flat[i * 2], 1.0 - flat[i * 2 + 1])
	return out


## Which of a unit's three looks a material carries.
##
## The state cannot be a tint on one shared material: several units in a fight
## are the same slug, so mutating the mesh's material would kill one Nob and
## darken all thirty. Variants are cached per (texture, state) and applied as
## per-instance surface overrides instead.
const STATE_ALIVE := "alive"
const STATE_DEAD := "dead"
const STATE_ACTING := "acting"


func material_for(slug: String, texture_name: Variant, state: String) -> StandardMaterial3D:
	if texture_name == null or str(texture_name).is_empty():
		return null
	var path := _root.path_join(slug).path_join("%s.png" % str(texture_name))
	var key := "%s|%s" % [path, state]
	if _materials.has(key):
		return _materials[key]

	var texture := _texture_for(slug, path)
	if texture == null:
		return null

	var material := StandardMaterial3D.new()
	material.albedo_texture = texture
	material.roughness = 0.85
	material.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS
	# Single-sided game meshes show holes from behind when culled; these are
	# viewed from every angle here, not just the game's fixed camera.
	material.cull_mode = BaseMaterial3D.CULL_DISABLED
	match state:
		STATE_DEAD:
			# albedo_color multiplies the texture, so the paint scheme survives
			# and the corpse just goes cold.
			material.albedo_color = Color(0.34, 0.35, 0.40)
		STATE_ACTING:
			material.emission_enabled = true
			material.emission = Color(1.0, 0.86, 0.55)
			material.emission_energy_multiplier = 0.35
	_materials[key] = material
	return material


func _texture_for(slug: String, path: String) -> ImageTexture:
	if _textures.has(path):
		return _textures[path]
	var image := Image.load_from_file(ProjectSettings.globalize_path(path))
	if image == null:
		_failures.append("%s: texture missing at %s" % [slug, path])
		_textures[path] = null
		return null
	image.generate_mipmaps()
	var texture := ImageTexture.create_from_image(image)
	_textures[path] = texture
	return texture


## Repaint ONE part's instance. Rigged units are split one surface per node,
## so the whole-mesh version would index surfaces that instance does not have.
func apply_part_state(node: MeshInstance3D, slug: String, part_name: String, state: String) -> void:
	if node == null or node.get_surface_override_material_count() < 1:
		return
	for part_value in entry(slug).get("parts", []):
		var part: Dictionary = part_value
		if str(part.get("name", "")) == part_name:
			node.set_surface_override_material(0, material_for(slug, part.get("texture"), state))
			return


## Point every surface of one instance at the variant for `state`.
func apply_state(node: MeshInstance3D, slug: String, state: String) -> void:
	var parts: Array = entry(slug).get("parts", [])
	for i in range(mini(parts.size(), node.get_surface_override_material_count())):
		var part: Dictionary = parts[i]
		node.set_surface_override_material(i, material_for(slug, part.get("texture"), state))
