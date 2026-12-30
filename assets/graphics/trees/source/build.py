"""Exports every tree to models/<name>.glb (LOD0, LOD1, LOD2), bakes the LOD2 billboards, writes models/manifest.json
and trees.blend.  python build.py [--no-bake] [tree ...]
"""
import json
import sys
from pathlib import Path
import bpy
import numpy as np
import cyc, scene, trees

ROOT = scene.ROOT
VIEWS, COLS, FW, FH = 8, 4, 256, 512                        # 4 x 2 frames of 256 x 512 = one 1K sheet


def bake_material(src, kind, tex=None):
    """Emits the surface colour (with vertex shading) or the crown normal; leaves keep their cut-out."""
    m = bpy.data.materials.new(f"{src}_{kind}"); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    new = lambda t: nt.nodes.new("ShaderNode" + t); link = nt.links.new
    out, em = new("OutputMaterial"), new("Emission")
    img = new("TexImage"); img.image = scene.image(f"{src}_albedo")
    if kind == "albedo":
        vc, mul = new("VertexColor"), new("VectorMath")
        vc.layer_name = "Col"; mul.operation = "MULTIPLY"
        link(img.outputs[0], mul.inputs[0]); link(vc.outputs[0], mul.inputs[1]); link(mul.outputs[0], em.inputs[0])
    else:
        at = new("VertexColor"); at.layer_name = "Nrm"; link(at.outputs[0], em.inputs[0])
    if src.startswith("leaves"):
        gt, tr, mx = new("Math"), new("BsdfTransparent"), new("MixShader")
        gt.operation = "GREATER_THAN"; gt.inputs[1].default_value = .5
        link(img.outputs[1], gt.inputs[0]); link(gt.outputs[0], mx.inputs[0]); link(tr.outputs[0], mx.inputs[1]); link(em.outputs[0], mx.inputs[2])
        link(mx.outputs[0], out.inputs[0])
    else:
        link(em.outputs[0], out.inputs[0])
    return m


def bake(name, parts, species, W, H):
    """Eight views, 45 degrees apart. View i is seen from Godot direction (sin a, 0, cos a)."""
    cyc.reset()
    cam = cyc.setup(FW * 2, FH * 2, 8)
    ob = scene.tree_object(name, parts, species)
    n = np.concatenate([parts["bark"]["n"], parts["leaves"]["n"]])
    ob.data.color_attributes.new("Nrm", "FLOAT_COLOR", "POINT").data.foreach_set("color", np.c_[n * .5 + .5, np.ones(len(n))].astype(np.float32).ravel())
    r = bpy.context.scene.render
    r.pixel_aspect_x, r.pixel_aspect_y = (1, 1)
    # square pixels are not needed: the frame is stretched onto a W x H quad
    ax, ay = W / FW, H / FH
    r.pixel_aspect_x, r.pixel_aspect_y = max(1, ax / ay), max(1, ay / ax)
    cam.data.sensor_fit = "VERTICAL"; cam.data.ortho_scale = H
    sheets = {}
    for kind in ("albedo", "normal"):
        for i, src in enumerate((f"bark_{species}", f"leaves_{species}")):
            ob.data.materials[i] = bake_material(src, kind)
        sheet = np.zeros((FH * 2, FW * COLS, 4), np.float32)
        for k in range(VIEWS):
            a = k / VIEWS * 2 * np.pi
            d = np.array([np.sin(a), -np.cos(a), 0])
            cam.location = d * 60 + np.array([0, 0, H / 2]); cam.rotation_euler = (np.pi / 2, 0, a)
            f = cyc.halve(cyc.render())
            if kind == "normal":
                al = np.maximum(f[..., 3:4], 1e-4)
                w = f[..., :3] / al * 2 - 1
                right = np.array([np.cos(a), np.sin(a), 0])
                v = np.stack([w @ right, w[..., 2], np.maximum(w @ d, .12)], -1)
                v /= np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-4)
                f = np.concatenate([(v * .5 + .5) * f[..., 3:4], f[..., 3:4]], -1)
            y, x = divmod(k, COLS)
            sheet[y * FH:(y + 1) * FH, x * FW:(x + 1) * FW] = f
        sheets[kind] = sheet
    return cyc.finish(sheets["albedo"], sheets["normal"], str(scene.TEX / f"billboard_{name}"))


def billboard_object(name, W, H):
    """Two triangles. UV covers one frame; the shader picks the frame and turns the quad."""
    v = [(-W / 2, 0, 0), (W / 2, 0, 0), (W / 2, 0, H), (-W / 2, 0, H)]
    m = scene.material("billboard", f"billboard_{name}")
    return cyc.mesh(f"{name}_LOD2", v, [np.array([[0, 1, 2, 3]])], None, [(0, 0), (1, 0), (1, 1), (0, 1)], [(0, -1, 0)] * 4, [m], [0])


def hulls(T):
    """Collision: each trunk as two 8-sided hulls, the flared foot (0-1.2 m) and the stem above it (to 5 m)."""
    out = []
    for i, tr in enumerate(T.trunks):
        fl = trees.flare_fn(np.random.default_rng(7 + i), *T.flare_args)
        th = np.arange(8) / 8 * trees.TAU
        def ring(z):
            u = np.interp(z, tr.p[:, 2], tr.s) / tr.length
            p, _, r = tr.at(u)
            r = r * np.broadcast_to(fl(np.array([[z]]), th[None]), (1, 8))[0].clip(0, 2.2) * .97
            return [[p[0] + r[k] * np.cos(th[k]), z, -(p[1] + r[k] * np.sin(th[k]))] for k in range(8)]   # Godot axes
        top = min(5.0, tr.p[-1, 2] * .6)
        out.append([[round(float(c), 3) for c in p] for z in (-.4, .25, 1.2) for p in ring(z)])
        out.append([[round(float(c), 3) for c in p] for z in (1.2, top) for p in ring(z)])
    return out


def main(names, do_bake):
    path = ROOT / "models" / "manifest.json"
    man = json.loads(path.read_text()) if path.exists() else {}
    grown = {}
    for name in names:
        sp, fn, what = trees.TREES[name]
        T = fn()
        (p0, t0), (p1, t1) = T.build(0), T.build(1)
        v = np.concatenate([p["v"] for p in p0.values()])
        W = round(float(np.linalg.norm(v[:, :2], axis=1).max()) * 2 * 1.03, 3)
        H = round(float(v[:, 2].max()) * 1.015, 3)
        if do_bake:
            print(name, "billboard coverage", round(bake(name, p0, sp, W, H), 3), flush=True)
        height = float(v[:, 2].max())
        man[name] = dict(species=sp, description=what, height_m=round(height, 1), width_m=round(W, 1),
                         triangles=dict(LOD0=t0, LOD1=t1, LOD2=2), lod1_from_m=round(18 + .7 * height), lod2_from_m=round(45 + 2.2 * height),
                         trunk_hulls=hulls(T))
        grown[name] = (sp, p0, p1, W, H)
    path.write_text(json.dumps({k: man[k] for k in trees.TREES if k in man}, indent=1))

    cyc.reset()
    x = 0
    for name, (sp, p0, p1, W, H) in grown.items():
        obs = [scene.tree_object(f"{name}_LOD0", p0, sp), scene.tree_object(f"{name}_LOD1", p1, sp), billboard_object(name, W, H)]
        bpy.ops.object.select_all(action="DESELECT")
        for o in obs:
            o.select_set(True)
        bpy.ops.export_scene.gltf(filepath=str(ROOT / "models" / f"{name}.glb"), export_format="GLB", use_selection=True, export_image_format="NONE",
                                  export_yup=True, export_apply=False, export_tangents=False, export_vertex_color="NAME", export_vertex_color_name="Col",
                                  export_animations=False, export_materials="EXPORT")
        x += W / 2 + 1
        for i, o in enumerate(obs):
            o.location = (x, i * 16, 0)
        x += W / 2 + 1
    if len(grown) == len(trees.TREES):
        blend = ROOT / "source" / "trees.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend), compress=True)
        bpy.ops.file.make_paths_relative()
        bpy.ops.wm.save_mainfile(compress=True)
        for b in blend.parent.glob("*.blend1"):
            b.unlink()


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args or list(trees.TREES), "--no-bake" not in sys.argv)
