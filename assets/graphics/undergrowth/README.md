# Undergrowth

7 shrubs and 3 ferns, each in two sizes: 20 models. All species are native to the Alaska Panhandle. They belong to the tree pack in `../trees`
and **use its two shaders, so keep that folder**. Made for Godot 4.8. Original work, generated from `source/`.

Open `demo/forest_floor.tscn` to see every plant in a row, and behind them a forest clearing with the plants where they really grow.

## Use
Drag `models/<plant>.glb` into a scene. Materials and LODs are set up on import. The origin is on the ground.
Turn plants at random about Y and scale them 0.8-1.2. Keep them upright: the billboard only turns about the vertical.
Plants have no collision, so the player can push through and crouch in them.

- **LOD0:** the mesh, 1,000-4,000 triangles
- **LOD1:** a billboard of 2 triangles with 8 baked views
- **LOD2:** nothing. Beyond the last distance the plant isn't drawn. The node itself stays in the scene. To free its memory as well, load and unload map sections.

| Plant | What it is | Height | LOD0 tris | Billboard from | Gone from |
|---|---|---|---|---|---|
| `blueberry_oval_leaf_a` | Full-grown, airy and layered, with berries | 1.66 m | 3,544 | 22 m | 110 m |
| `blueberry_oval_leaf_b` | Low, browsed by deer | 1.01 m | 1,920 | 18 m | 90 m |
| `menziesia_rusty_a` | Tall and straggly, branches in tiers, in flower | 2.07 m | 3,380 | 24 m | 122 m |
| `menziesia_rusty_b` | Younger, half height | 1.43 m | 1,900 | 21 m | 103 m |
| `devils_club_a` | Mature thicket with berry cones | 2.21 m | 3,246 | 25 m | 126 m |
| `devils_club_b` | Young plant, chest-high leaves | 1.13 m | 1,462 | 19 m | 94 m |
| `thimbleberry_a` | Thicket in flower and fruit | 1.3 m | 3,914 | 20 m | 99 m |
| `thimbleberry_b` | Low patch | 0.79 m | 2,336 | 17 m | 84 m |
| `labrador_tea_a` | Dense bog bush in flower | 0.71 m | 2,904 | 16 m | 81 m |
| `labrador_tea_b` | Small clump | 0.42 m | 1,452 | 15 m | 73 m |
| `currant_stink_a` | Tall streamside bush with strings of blue berries | 2.14 m | 3,200 | 25 m | 124 m |
| `currant_stink_b` | Younger, half height | 1.25 m | 1,544 | 19 m | 97 m |
| `dogwood_red_osier_a` | Full thicket, flowers and white berries, red stems | 2.45 m | 3,348 | 27 m | 134 m |
| `dogwood_red_osier_b` | Low regrowth, very red | 1.38 m | 1,628 | 20 m | 101 m |
| `fern_sword_a` | Old crown, waist-high, dead fronds around the foot | 0.85 m | 3,100 | 17 m | 86 m |
| `fern_sword_b` | Younger, knee-high | 0.57 m | 1,424 | 15 m | 77 m |
| `fern_wood_a` | Full crown of lacy fronds | 0.71 m | 2,320 | 16 m | 81 m |
| `fern_wood_b` | Small, low | 0.47 m | 1,240 | 15 m | 74 m |
| `fern_ostrich_a` | Tall vase of plumes with spore fronds | 1.35 m | 1,970 | 20 m | 100 m |
| `fern_ostrich_b` | Younger vase, knee-high | 0.83 m | 1,186 | 17 m | 85 m |

## Where they grow
| Place | Plants |
|---|---|
| Spruce and hemlock forest | oval-leaf blueberry, rusty menziesia, spreading wood fern |
| Wet, rich ground, gullies, seeps | devil's club, stink currant, spreading wood fern |
| Shady slopes | western sword fern |
| Stream banks and floodplains | ostrich fern, red-osier dogwood, stink currant |
| Clearings, avalanche chutes, roadsides, around the site's buildings | thimbleberry, red-osier dogwood |
| Bogs, next to the shore pines | Labrador tea |

Plant them in drifts of one or two species. An even mix looks like a garden.

## Textures
| Set | Size | Maps |
|---|---|---|
| `leaves_<species>`, larger plants: `oval_leaf_blueberry`, `rusty_menziesia`, `devils_club`, `thimbleberry`, `stink_currant`, `red_osier_dogwood`, `ostrich_fern` | 2048 | albedo with alpha, normal, orm |
| `leaves_<species>`, smaller plants: `labrador_tea`, `western_sword_fern`, `spreading_wood_fern` | 1024 | albedo with alpha, normal, orm |
| `bark_<species>` (stems) | 1024 | albedo, normal, orm |
| `billboard_<plant>` | 1024 | albedo with alpha, normal |

orm = R occlusion, G roughness, B metallic. The roughness map makes berries and sword fern glossy, petals and woolly stems matte.
All have mipmaps and are GPU-compressed on import: BC7 for colour and orm, BC5 for normals (OpenGL, Y+).

## Changing the look
- `materials/leaves_<species>.tres`: `tint` for autumn or sickly colours, `translucency`, and `underside` for the leaf backs. Give `materials/billboard_<plant>.tres` the same `tint`.
- LOD distances are in `models/manifest.json` (`billboard_from_m`, `hide_from_m`). Reimport the models after a change.
- For dense ground cover put the meshes in MultiMeshInstance3D nodes, one per 15-25 m patch, and copy the visibility ranges.

## Rebuilding
`source/` is ignored by Godot. Needs `pip install bpy numpy scipy pillow`. `python build_plants.py [species]` builds everything, then `python make_demo.py` the demo.
Each plant is one file in `source/plants/`, with the botanical measurements it follows at the top.
