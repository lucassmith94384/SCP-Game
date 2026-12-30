"""Writes demo/forest_floor.tscn: a line-up of all plants, and behind it a clearing in the forest with plants where they really grow.
Uses the tree pack."""
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLANTS = json.loads((ROOT / "models/manifest.json").read_text())
TREES = ["spruce_sitka_a", "spruce_sitka_b", "hemlock_western_a", "hemlock_western_b", "redcedar_western_a", "redcedar_western_b", "pine_shore_b", "maple_douglas_b"]
R = random.Random(11)

ids = {n: i + 1 for i, n in enumerate(list(PLANTS) + TREES)}
out = ["[gd_scene format=3]\n\n"]
for n, i in ids.items():
    out.append(f'[ext_resource type="PackedScene" path="res://assets/graphics/{"undergrowth" if n in PLANTS else "trees"}/models/{n}.glb" id="{i}"]\n')
out.append('''
[sub_resource type="ProceduralSkyMaterial" id="skymat"]
sky_top_color = Color(0.36, 0.43, 0.5, 1)
sky_horizon_color = Color(0.66, 0.7, 0.73, 1)
ground_bottom_color = Color(0.12, 0.13, 0.12, 1)
ground_horizon_color = Color(0.6, 0.64, 0.66, 1)

[sub_resource type="Sky" id="sky"]
sky_material = SubResource("skymat")

[sub_resource type="Environment" id="env"]
background_mode = 2
sky = SubResource("sky")
ambient_light_source = 3
tonemap_mode = 4
ssao_enabled = true
fog_enabled = true
fog_light_color = Color(0.6, 0.66, 0.68, 1)
fog_density = 0.008
fog_sky_affect = 0.4

[sub_resource type="StandardMaterial3D" id="soil"]
albedo_color = Color(0.15, 0.125, 0.085, 1)
roughness = 1.0

[sub_resource type="PlaneMesh" id="plane"]
material = SubResource("soil")
size = Vector2(400, 400)

[sub_resource type="WorldBoundaryShape3D" id="floor"]

[node name="ForestFloor" type="Node3D"]

[node name="WorldEnvironment" type="WorldEnvironment" parent="."]
environment = SubResource("env")

[node name="Sun" type="DirectionalLight3D" parent="."]
transform = Transform3D(0.766, 0.413, -0.492, 0, 0.766, 0.643, 0.643, -0.492, 0.587, 0, 40, 0)
light_color = Color(1, 0.95, 0.86, 1)
light_energy = 1.7
shadow_enabled = true
directional_shadow_max_distance = 60.0

[node name="Camera" type="Camera3D" parent="."]
transform = Transform3D(1, 0, 0, 0, 0.99, 0.139, 0, -0.139, 0.99, 0, 2.6, 13)
current = true
fov = 70.0
far = 800.0

[node name="Ground" type="StaticBody3D" parent="."]

[node name="Mesh" type="MeshInstance3D" parent="Ground"]
mesh = SubResource("plane")

[node name="Shape" type="CollisionShape3D" parent="Ground"]
shape = SubResource("floor")

[node name="LineUp" type="Node3D" parent="."]

[node name="Trees" type="Node3D" parent="."]

[node name="Plants" type="Node3D" parent="."]
''')


def put(parent, name, model, x, z, turn=None, scale=None):
    a = R.uniform(0, math.tau) if turn is None else turn
    s = R.uniform(.82, 1.18) if scale is None else scale
    c, d = math.cos(a) * s, math.sin(a) * s
    out.append(f'\n[node name="{name}" parent="{parent}" instance=ExtResource("{ids[model]}")]\ntransform = Transform3D({c:.4f}, 0, {d:.4f}, 0, {s:.4f}, 0, {-d:.4f}, 0, {c:.4f}, {x:.2f}, 0, {z:.2f})\n')


for row, keys in enumerate(([n for n in PLANTS if n.endswith("_a")], [n for n in PLANTS if n.endswith("_b")])):
    width = sum(PLANTS[n]["width_m"] * .9 + .35 for n in keys); x = -width / 2
    for n in keys:
        w = PLANTS[n]["width_m"] * .9 + .35; x += w / 2
        put("LineUp", n, n, x, 2.6 * row, 0, 1); x += w / 2

taken = []
for i in range(70):                                          # trees keep a clearing free in the middle
    while True:
        x, z = R.uniform(-55, 55), R.uniform(-75, -7)
        if math.hypot(x, (z + 17) * .9) > 10 and all((x - a) ** 2 + (z - b) ** 2 > 4.6 ** 2 for a, b in taken):
            break
    taken.append((x, z)); put("Trees", f"T{i:03d}", R.choice(TREES[:6] if R.random() < .93 else TREES[6:]), x, z)

# Patches: each spot has a few species that share a habitat, so plants grow in drifts and not in a random mix
HABITATS = [(["blueberry_oval_leaf", "menziesia_rusty", "fern_wood", "blueberry_oval_leaf"], 5), (["devils_club", "fern_wood", "currant_stink"], 4), (["fern_sword", "fern_sword", "fern_wood"], 4),
            (["fern_ostrich", "currant_stink", "dogwood_red_osier"], 2), (["thimbleberry", "dogwood_red_osier"], 2), (["labrador_tea"], 1)]
k, spots = 0, []
for _ in range(75):
    kinds = R.choices([h for h, _ in HABITATS], [w for _, w in HABITATS])[0]
    cx, cz = R.uniform(-34, 34), R.uniform(-52, -6)
    for _ in range(R.randint(5, 10)):
        n = f"{R.choice(kinds)}_{R.choice('aab')}"
        x, z = cx + R.gauss(0, 2.0), min(cz + R.gauss(0, 2.0), -4.2)
        gap = PLANTS[n]["width_m"] * .32
        if any((x - a) ** 2 + (z - b) ** 2 < (gap + g) ** 2 for a, b, g in spots) or any((x - a) ** 2 + (z - b) ** 2 < 1.1 for a, b in taken):
            continue
        spots.append((x, z, gap)); put("Plants", f"P{k:03d}", n, x, z); k += 1
(ROOT / "demo").mkdir(exist_ok=True)
(ROOT / "demo/forest_floor.tscn").write_text("".join(out))
print(k, "plants,", len(taken), "trees")
