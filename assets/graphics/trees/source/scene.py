"""Turns the grown trees into Blender objects with preview materials."""
from pathlib import Path
import bpy
import numpy as np
import cyc

ROOT = Path(__file__).resolve().parent.parent
TEX = ROOT / "textures"


def image(name, data=False):
    im = bpy.data.images.load(str(TEX / f"{name}.png"), check_existing=True)
    if data:
        im.colorspace_settings.name = "Non-Color"
    return im


def material(kind, name):
    """Preview material for Blender. Godot replaces it with materials/<name>.tres."""
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; b = nt.nodes["Principled BSDF"]
    new = lambda t: nt.nodes.new("ShaderNode" + t); link = nt.links.new
    col = new("TexImage"); col.image = image(f"{name}_albedo")
    nrm = new("TexImage"); nrm.image = image(f"{name}_normal", True)
    nm = new("NormalMap"); link(nrm.outputs[0], nm.inputs["Color"]); link(nm.outputs[0], b.inputs["Normal"])
    vc, mul = new("VertexColor"), new("Mix")
    mul.data_type, mul.blend_type = "RGBA", "MULTIPLY"; mul.inputs[0].default_value = 1
    vc.layer_name = "Col"
    if kind == "billboard":
        link(col.outputs[0], b.inputs["Base Color"])
    else:
        link(col.outputs[0], mul.inputs[6]); link(vc.outputs[0], mul.inputs[7]); link(mul.outputs[2], b.inputs["Base Color"])
    if kind == "bark":
        orm, sep = new("TexImage"), new("SeparateColor")
        orm.image = image(f"{name}_orm", True)
        link(orm.outputs[0], sep.inputs[0]); link(sep.outputs[1], b.inputs["Roughness"]); link(sep.outputs[2], b.inputs["Metallic"])
    else:
        gt = new("Math"); gt.operation = "GREATER_THAN"; gt.inputs[1].default_value = .5
        link(col.outputs[1], gt.inputs[0]); link(gt.outputs[0], b.inputs["Alpha"])
        b.inputs["Roughness"].default_value = .8
        b.inputs["Specular IOR Level"].default_value = .25
        m.use_backface_culling = False
    return m


def tree_object(name, parts, species):
    V, N, UV, F, C, M = [], [], [], [], [], []
    k = 0
    mats = [material("bark", f"bark_{species}"), material("leaves", f"leaves_{species}")]
    for i, key in enumerate(("bark", "leaves")):
        p = parts[key]
        q = p["q"]
        if key == "bark":                                    # outward winding: compare with the stored normals
            g = np.cross(p["v"][q[:, 1]] - p["v"][q[:, 0]], p["v"][q[:, 3]] - p["v"][q[:, 0]])
            flip = (g * p["n"][q].mean(1)).sum(1) < 0
            q = np.where(flip[:, None], q[:, ::-1], q)
        V.append(p["v"]); N.append(p["n"]); F.append(q + k); UV.append(p["uv"][q].reshape(-1, 2))
        C.append(np.repeat(p["ao"][:, None], 3, 1)); M.append(np.full(len(q), i)); k += len(p["v"])
    f = np.concatenate(F)
    return cyc.mesh(name, np.concatenate(V), [f], np.concatenate(C), np.concatenate(UV), np.concatenate(N), mats, np.concatenate(M))
