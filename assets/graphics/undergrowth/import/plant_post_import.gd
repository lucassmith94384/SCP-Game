@tool
extends EditorScenePostImport
## Sets up an imported plant: LOD distances and shared bounds. Values come from models/manifest.json.
## Undergrowth has no collision, so the player can push through it.

const MARGIN := 1.0  # metres of overlap, so a LOD doesn't flicker at its border


func _post_import(scene: Node) -> Object:
	var file := get_source_file()
	var plant := file.get_file().get_basename()
	var manifest: Dictionary = JSON.parse_string(FileAccess.get_file_as_string(file.get_base_dir().path_join("manifest.json")))
	if not manifest.has(plant):
		push_error("%s is missing in manifest.json" % plant)
		return scene
	var info: Dictionary = manifest[plant]
	# LOD0 is the mesh, LOD1 the billboard. LOD2 is nothing: beyond hide_from_m the plant is not drawn at all.
	var ranges := {
		"LOD0": [0.0, info["billboard_from_m"]],
		"LOD1": [info["billboard_from_m"], info["hide_from_m"]],
	}
	# All LODs get the same bounds: Godot measures the distance to their centre, and the billboard turns.
	var lods: Array[MeshInstance3D] = []
	var reach := 0.0
	var top := 0.0
	for node: MeshInstance3D in scene.find_children("*", "MeshInstance3D", true, false):
		var box := node.get_aabb()
		reach = maxf(reach, maxf(maxf(absf(box.position.x), absf(box.end.x)), maxf(absf(box.position.z), absf(box.end.z))))
		top = maxf(top, box.end.y)
		lods.append(node)
	for node in lods:
		var lod := String(node.name).right(4)
		node.name = lod
		node.custom_aabb = AABB(Vector3(-reach, -0.1, -reach), Vector3(reach * 2.0, top + 0.1, reach * 2.0))
		node.visibility_range_begin = ranges[lod][0]
		node.visibility_range_end = ranges[lod][1]
		node.visibility_range_begin_margin = MARGIN if ranges[lod][0] > 0.0 else 0.0
		node.visibility_range_end_margin = MARGIN
	return scene
