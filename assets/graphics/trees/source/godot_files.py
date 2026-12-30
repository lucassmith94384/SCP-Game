"""Writes materials/*.tres, the .import settings and demo/tree_showcase.tscn. Run after build.py; Godot fills in the rest."""
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = "res://assets/graphics/trees"
MAN = json.loads((ROOT / "models/manifest.json").read_text())
SPECIES = sorted({m["species"] for m in MAN.values()})
ext = lambda i, kind, path: f'[ext_resource type="{kind}" path="{RES}/{path}" id="{i}"]\n'


def bark(sp):
    return ('[gd_resource type="ORMMaterial3D" format=3]\n\n' + ext(1, "Texture2D", f"textures/bark_{sp}_albedo.png") + ext(2, "Texture2D", f"textures/bark_{sp}_orm.png")
            + ext(3, "Texture2D", f"textures/bark_{sp}_normal.png") + '\n[resource]\nvertex_color_use_as_albedo = true\nalbedo_texture = ExtResource("1")\norm_texture = ExtResource("2")\n'
            'normal_enabled = true\nnormal_texture = ExtResource("3")\nao_light_affect = 0.25\ntexture_filter = 5\n')


def cutout(shader, tex):
    return ('[gd_resource type="ShaderMaterial" format=3]\n\n' + ext(1, "Shader", f"shaders/{shader}.gdshader") + ext(2, "Texture2D", f"textures/{tex}_albedo.png")
            + ext(3, "Texture2D", f"textures/{tex}_normal.png") + '\n[resource]\nshader = ExtResource("1")\nshader_parameter/albedo_texture = ExtResource("2")\nshader_parameter/normal_texture = ExtResource("3")\n')


def texture_import(name):
    normal = name.endswith("_normal")
    return ('[remap]\n\nimporter="texture"\ntype="CompressedTexture2D"\n\n[deps]\n\n' f'source_file="{RES}/textures/{name}.png"\n\n[params]\n\n'
            f'compress/mode=2\ncompress/high_quality={"false" if normal else "true"}\ncompress/normal_map={1 if normal else 2}\nmipmaps/generate=true\nmipmaps/limit=-1\nroughness/mode=1\n'
            'process/fix_alpha_border=false\ndetect_3d/compress_to=0\n')


def model_import(name, sp):
    mats = ",\n".join(f'"{m}": {{\n"use_external/enabled": true,\n"use_external/path": "{RES}/materials/{m}.tres"\n}}' for m in (f"bark_{sp}", f"leaves_{sp}", f"billboard_{name}"))
    return ('[remap]\n\nimporter="scene"\nimporter_version=1\ntype="PackedScene"\n\n[deps]\n\n' f'source_file="{RES}/models/{name}.glb"\n\n[params]\n\n'
            'meshes/ensure_tangents=true\nmeshes/generate_lods=false\nmeshes/create_shadow_meshes=true\nmeshes/light_baking=1\nanimation/import=false\n'
            f'import_script/path="{RES}/import/tree_post_import.gd"\n_subresources={{\n"materials": {{\n{mats}\n}}\n}}\n')


def demo():
    """A line-up of all trees along the front and a mixed forest behind it."""
    rnd = random.Random(5)
    names = list(MAN)
    head = '[gd_scene format=3]\n\n' + "".join(f'[ext_resource type="PackedScene" path="{RES}/models/{n}.glb" id="{i + 1}"]\n' for i, n in enumerate(names))
    head += '''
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
fog_light_color = Color(0.62, 0.67, 0.7, 1)
fog_density = 0.0022
fog_sky_affect = 0.3

[sub_resource type="StandardMaterial3D" id="soil"]
albedo_color = Color(0.13, 0.15, 0.085, 1)
roughness = 1.0

[sub_resource type="PlaneMesh" id="plane"]
material = SubResource("soil")
size = Vector2(900, 900)

[sub_resource type="WorldBoundaryShape3D" id="floor"]

[node name="TreeShowcase" type="Node3D"]

[node name="WorldEnvironment" type="WorldEnvironment" parent="."]
environment = SubResource("env")

[node name="Sun" type="DirectionalLight3D" parent="."]
transform = Transform3D(0.766, 0.413, -0.492, 0, 0.766, 0.643, 0.643, -0.492, 0.587, 0, 40, 0)
light_color = Color(1, 0.95, 0.88, 1)
light_energy = 1.6
shadow_enabled = true
directional_shadow_max_distance = 160.0

[node name="Camera" type="Camera3D" parent="."]
transform = Transform3D(1, 0, 0, 0, 0.996, 0.087, 0, -0.087, 0.996, 0, 5, 62)
current = true
far = 1500.0

[node name="Ground" type="StaticBody3D" parent="."]

[node name="Mesh" type="MeshInstance3D" parent="Ground"]
mesh = SubResource("plane")

[node name="Shape" type="CollisionShape3D" parent="Ground"]
shape = SubResource("floor")

[node name="LineUp" type="Node3D" parent="."]

[node name="Forest" type="Node3D" parent="."]
'''
    out, x = [], 0
    spots = []
    for i, n in enumerate(names):
        w = max(MAN[n]["width_m"], 3) * .52 + .4
        x += w; spots.append((i, n, x)); x += w
    for i, n, px in spots:
        out.append(f'\n[node name="{n}" parent="LineUp" instance=ExtResource("{i + 1}")]\ntransform = Transform3D(1, 0, 0, 0, 1, 0, 0, 0, 1, {px - x / 2:.2f}, 0, 0)\n')
    common = [n for n in names if n.startswith(("spruce", "hemlock", "redcedar", "cedar"))]
    placed, k = [], 0
    while k < 260:
        px, pz = rnd.uniform(-170, 170), rnd.uniform(-260, -22)
        if any((px - a) ** 2 + (pz - b) ** 2 < 5.2 ** 2 for a, b in placed):
            continue
        n = rnd.choice(common) if rnd.random() < .85 else rnd.choice(names)
        a, s = rnd.uniform(0, math.tau), rnd.uniform(.85, 1.15)
        c, d = math.cos(a) * s, math.sin(a) * s
        out.append(f'\n[node name="T{k:03d}" parent="Forest" instance=ExtResource("{names.index(n) + 1}")]\ntransform = Transform3D({c:.4f}, 0, {d:.4f}, 0, {s:.4f}, 0, {-d:.4f}, 0, {c:.4f}, {px:.2f}, 0, {pz:.2f})\n')
        placed.append((px, pz)); k += 1
    return head + "".join(out)


if __name__ == "__main__":
    for d in ("materials", "demo"):
        (ROOT / d).mkdir(exist_ok=True)
    for sp in SPECIES:
        (ROOT / f"materials/bark_{sp}.tres").write_text(bark(sp))
        (ROOT / f"materials/leaves_{sp}.tres").write_text(cutout("leaves", f"leaves_{sp}"))
    for n, m in MAN.items():
        (ROOT / f"materials/billboard_{n}.tres").write_text(cutout("billboard", f"billboard_{n}"))
        (ROOT / f"models/{n}.glb.import").write_text(model_import(n, m["species"]))
    for p in sorted((ROOT / "textures").glob("*.png")):
        (ROOT / f"textures/{p.name}.import").write_text(texture_import(p.stem))
    (ROOT / "demo/tree_showcase.tscn").write_text(demo())
