# Trees

14 trees in 7 species for an island in the fjords of the Alaska Panhandle. Made for Godot 4.8 (Forward+, Vulkan or D3D12).
Everything here is original work, generated from `source/`.

Open `demo/tree_showcase.tscn` to see all of them in front of a small forest.

## Use
Drag `models/<tree>.glb` into a scene. LOD distances, materials and trunk collision are set up on import.
The origin is on the ground. Trunks go about 0.6 m below it, so trees can stand on slopes.
Turn trees at random about Y and scale them 0.85-1.15, and the repeats disappear. Keep the scale uniform and the trunk
upright: the LOD2 billboard only turns about the vertical.

| Tree | What it is | Height | LOD0 tris | LOD1 tris | LOD1 / LOD2 from |
|---|---|---|---|---|---|
| `spruce_sitka_a` | Mature Sitka spruce, buttressed trunk, clear lower stem with dead snags | 34.6 m | 19,140 | 1,660 | 42 / 121 m |
| `spruce_sitka_b` | Sitka spruce, dense and conical, branches almost to the ground | 23.6 m | 16,956 | 1,592 | 35 / 97 m |
| `spruce_sitka_c` | Young Sitka spruce, full to the ground, good cover | 9.5 m | 10,696 | 1,260 | 25 / 66 m |
| `hemlock_western_a` | Mature western hemlock with a nodding top | 28.0 m | 17,980 | 1,560 | 38 / 107 m |
| `hemlock_western_b` | Younger western hemlock, soft drooping branches | 14.9 m | 12,912 | 1,332 | 28 / 78 m |
| `pine_shore_a` | Tall shore pine, open crown of tufts | 14.3 m | 10,528 | 668 | 28 / 76 m |
| `pine_shore_b` | Stunted, twisted shore pine of bogs and headlands | 7.6 m | 8,980 | 596 | 23 / 62 m |
| `pine_shore_c` | Wind-swept shore pine leaning to +X, for the coast | 11.8 m | 9,512 | 620 | 26 / 71 m |
| `redcedar_western_a` | Old western redcedar with a wide fluted base | 29.3 m | 18,856 | 1,668 | 39 / 110 m |
| `redcedar_western_b` | Younger western redcedar, sweeping branches to the ground | 16.2 m | 14,236 | 1,420 | 29 / 81 m |
| `cedar_yellow_a` | Alaska yellow-cedar, narrow with limp hanging sprays | 20.9 m | 14,612 | 1,616 | 33 / 91 m |
| `maple_douglas_a` | Douglas maple, multi-stemmed understorey tree | 9.6 m | 13,824 | 1,136 | 25 / 66 m |
| `maple_douglas_b` | Small Douglas maple, shrubby, for clearings and stream banks | 6.1 m | 8,736 | 828 | 22 / 58 m |
| `hickory_shagbark_a` | Shagbark hickory, straight trunk with peeling plates, tall oval crown | 22.5 m | 18,688 | 1,196 | 34 / 95 m |

LOD2 is a billboard of 2 triangles that shows one of 8 baked views, depending on the side you see.

## Where they grow
- **Forest:** hemlock and spruce make up most of it, redcedar between them.
- **Bogs and headlands:** shore pine and yellow-cedar. `pine_shore_c` leans to +X, so turn it away from the sea wind.
- **Clearings, streams, forest edge:** Douglas maple, sparingly.
- **Hickory is not native to Alaska.** It comes from eastern North America, so a tree on the island was planted by someone:
  use it on the site's grounds, or as a sign that something is off.

## Textures
| Set | Size | Maps |
|---|---|---|
| `bark_<species>` | 2048 | albedo, normal, orm (R occlusion, G roughness, B metallic) |
| `leaves_<species>` | 1024 | albedo with alpha, normal |
| `billboard_<tree>` | 1024 | albedo with alpha, normal |

All have mipmaps and are compressed for the GPU on import: BC7 for colour and orm, BC5 for normals (OpenGL, Y+).
Albedo is sRGB, the rest is linear. Bark tiles in both directions.

## Changing the look
- `materials/leaves_<species>.tres`: `tint` for autumn or sickly colours, `translucency` for sun through the leaves.
  Give `materials/billboard_<tree>.tres` the same `tint`, so far trees match.
- LOD distances are in `models/manifest.json` (`lod1_from_m`, `lod2_from_m`). Reimport the models after a change.
- For large forests, put the meshes in MultiMeshInstance3D nodes, one per 30-50 m patch, and copy the visibility ranges.
  The shaders work with it.

## Not included
There is no wind yet. Trees have no navigation obstacles, so bake navmeshes with the trunk colliders included.

## Rebuilding
`source/` is ignored by Godot. It needs `pip install bpy numpy scipy pillow`. Run in this order: `bark.py`, `sprays.py`,
`build.py`, `godot_files.py`. `trees.py` holds the shape of every tree, and `trees.blend` all meshes for editing by hand.
