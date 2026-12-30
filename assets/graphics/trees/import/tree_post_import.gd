@tool
extends EditorScenePostImport
## Sets up an imported tree: LOD distances, shared bounds and trunk collision. Values come from models/manifest.json.

const MARGIN := 2.0  # metres of overlap, so a LOD doesn't flicker at its border


func _post_import(scene: Node) -> Object:
	var file := get_source_file()
	var tree_name := file.get_file().get_basename()
	var manifest: Dictionary = JSON.parse_string(FileAccess.get_file_as_string(file.get_base_dir().path_join("manifest.json")))
	if not manifest.has(tree_name):
		push_error("%s is missing in manifest.json" % tree_name)
		return scene
	var info: Dictionary = manifest[tree_name]
	var near: float = info["lod1_from_m"]
	var far: float = info["lod2_from_m"]
	var ranges := {"LOD0": [0.0, near], "LOD1": [near, far], "LOD2": [far, 0.0]}

	# All LODs get the same bounds: Godot measures the distance to their centre, and the LOD2 quad turns.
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
		node.custom_aabb = AABB(Vector3(-reach, -0.6, -reach), Vector3(reach * 2.0, top + 0.6, reach * 2.0))
		node.visibility_range_begin = ranges[lod][0]
		node.visibility_range_end = ranges[lod][1]
		node.visibility_range_begin_margin = MARGIN if ranges[lod][0] > 0.0 else 0.0
		node.visibility_range_end_margin = MARGIN if ranges[lod][1] > 0.0 else 0.0

	var body := StaticBody3D.new()
	body.name = "Collision"
	scene.add_child(body)
	body.owner = scene
	for points: Array in info["trunk_hulls"]:
		var hull := PackedVector3Array()
		for p: Array in points:
			hull.append(Vector3(p[0], p[1], p[2]))
		var shape := ConvexPolygonShape3D.new()
		shape.points = hull
		var node := CollisionShape3D.new()
		node.name = "Trunk%d" % body.get_child_count()
		node.shape = shape
		body.add_child(node)
		node.owner = scene
	return scene
