"""Builds the undergrowth: leaf sheets, stem textures, models (LOD0 mesh, LOD1 billboard), billboards, manifest and Godot files.

python build_plants.py [--no-sheets] [--no-bake] [--draft] [species ...]
"""
import importlib
import json
import sys
from plantlib import *
import bpy
import build as tree_build                                   # the tree pack's billboard baker

SPECIES = ["oval_leaf_blueberry", "rusty_menziesia", "devils_club", "thimbleberry", "labrador_tea", "stink_currant", "red_osier_dogwood",
           "western_sword_fern", "spreading_wood_fern", "ostrich_fern"]
DRAFT = "--draft" in sys.argv                                # quick look: 1K sheets, tiny billboards
if DRAFT:
    tree_build.FW, tree_build.FH = 64, 128
RES, TREES = "res://assets/graphics/undergrowth", "res://assets/graphics/trees"


def measure(parts):
    v = np.concatenate([p["v"] for p in parts.values()])
    return float(np.linalg.norm(v[:, :2], axis=1).max()) * 2, float(v[:, 2].max())


def export(name, sp, parts, W, H):
    cyc.reset()
    obs = [scene.tree_object(f"{name}_LOD0", parts, sp), tree_build.billboard_object(name, W, H)]
    obs[1].name = f"{name}_LOD1"
    for o in obs:
        o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=str(ROOT / "models" / f"{name}.glb"), export_format="GLB", use_selection=True, export_image_format="NONE", export_yup=True,
                              export_tangents=False, export_vertex_color="NAME", export_vertex_color_name="Col", export_animations=False, export_materials="EXPORT")


def ext(i, kind, path, root=RES):
    return f'[ext_resource type="{kind}" path="{root}/{path}" id="{i}"]\n'


def godot_files(man):
    """Materials and import settings. Shaders come from the tree pack."""
    tex = lambda t: ext(2, "Texture2D", f"textures/{t}_albedo.png") + ext(3, "Texture2D", f"textures/{t}_normal.png")
    use = '\n[resource]\nshader = ExtResource("1")\nshader_parameter/albedo_texture = ExtResource("2")\nshader_parameter/normal_texture = ExtResource("3")\n'
    for sp in {m["species"] for m in man.values()}:
        mod = importlib.import_module("plants." + sp)
        (ROOT / f"materials/bark_{sp}.tres").write_text(
            '[gd_resource type="ORMMaterial3D" format=3]\n\n' + ext(1, "Texture2D", f"textures/bark_{sp}_orm.png") + tex(f"bark_{sp}")
            + '\n[resource]\nvertex_color_use_as_albedo = true\nalbedo_texture = ExtResource("2")\norm_texture = ExtResource("1")\nnormal_enabled = true\n'
            'normal_texture = ExtResource("3")\nao_light_affect = 0.25\ntexture_filter = 5\n')
        extra = "".join(f"shader_parameter/{k} = {v}\n" for k, v in getattr(mod, "SHADER", {}).items())
        (ROOT / f"materials/leaves_{sp}.tres").write_text('[gd_resource type="ShaderMaterial" format=3]\n\n' + ext(1, "Shader", "shaders/leaves.gdshader", TREES) + tex(f"leaves_{sp}")
                                                             + ext(4, "Texture2D", f"textures/leaves_{sp}_orm.png") + use + 'shader_parameter/orm_texture = ExtResource("4")\nshader_parameter/roughness = 1.0\n' + extra)
    for n, m in man.items():
        (ROOT / f"materials/billboard_{n}.tres").write_text('[gd_resource type="ShaderMaterial" format=3]\n\n' + ext(1, "Shader", "shaders/billboard.gdshader", TREES) + tex(f"billboard_{n}") + use
                                                            + "shader_parameter/shade = 0.85\n")
        mats = ",\n".join(f'"{k}": {{\n"use_external/enabled": true,\n"use_external/path": "{RES}/materials/{k}.tres"\n}}' for k in (f"bark_{m['species']}", f"leaves_{m['species']}", f"billboard_{n}"))
        (ROOT / f"models/{n}.glb.import").write_text(
            '[remap]\n\nimporter="scene"\nimporter_version=1\ntype="PackedScene"\n\n[deps]\n\n' f'source_file="{RES}/models/{n}.glb"\n\n[params]\n\nmeshes/ensure_tangents=true\n'
            'meshes/generate_lods=false\nmeshes/create_shadow_meshes=true\nmeshes/light_baking=1\nanimation/import=false\n'
            f'import_script/path="{RES}/import/plant_post_import.gd"\n_subresources={{\n"materials": {{\n{mats}\n}}\n}}\n')
    for p in (ROOT / "textures").glob("*.png"):
        nrm = p.stem.endswith("_normal")
        (ROOT / f"textures/{p.name}.import").write_text(
            '[remap]\n\nimporter="texture"\ntype="CompressedTexture2D"\n\n[deps]\n\n' f'source_file="{RES}/textures/{p.name}"\n\n[params]\n\ncompress/mode=2\n'
            f'compress/high_quality={"false" if nrm else "true"}\ncompress/normal_map={1 if nrm else 2}\nmipmaps/generate=true\nmipmaps/limit=-1\nroughness/mode=1\nprocess/fix_alpha_border=false\ndetect_3d/compress_to=0\n')


def main(species, sheets, bake):
    path = ROOT / "models/manifest.json"
    man = json.loads(path.read_text()) if path.exists() else {}
    for sp in species:
        mod = importlib.import_module("plants." + sp)
        if sheets:
            print(sp, "sheet coverage", round(render_sheet(sp, mod.sheet(), getattr(mod, "SIZE", 1024) if not DRAFT else 1024), 3), flush=True)
            save_stem(sp, *mod.stem())
        for name, (fn, what) in mod.VARIANTS.items():
            p0, t0 = fn().build()
            w, h = measure(p0); W, H = round(w * 1.03, 3), round(h * 1.02, 3)
            if bake or not (scene.TEX / f"billboard_{name}_albedo.png").exists():
                dark = {**p0, "bark": {**p0["bark"], "ao": p0["bark"]["ao"] * .5}}   # stems sit in their own shade
                tree_build.bake(name, dark, sp, W, H)
            export(name, sp, p0, W, H)
            man[name] = dict(species=sp, description=what, height_m=round(h, 2), width_m=round(w, 2), triangles=dict(LOD0=t0, LOD1=2),
                             billboard_from_m=round(12 + 6 * h), hide_from_m=round(60 + 30 * h))
            print(f"{name}: {h:.2f} m high, {w:.2f} m wide, LOD0 {t0} ({len(p0['bark']['q']) * 2} stem)" + ("" if 1000 <= t0 <= 4000 else "  <-- outside 1000-4000"), flush=True)
    order = [n for sp in SPECIES if (HERE / f"plants/{sp}.py").exists() for n in importlib.import_module("plants." + sp).VARIANTS]
    man = {n: man[n] for n in order if n in man}
    path.write_text(json.dumps(man, indent=1))
    godot_files(man)


if __name__ == "__main__":
    main([a for a in sys.argv[1:] if not a.startswith("--")] or SPECIES, "--no-sheets" not in sys.argv, "--no-bake" not in sys.argv)
