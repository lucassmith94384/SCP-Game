"""Small Cycles helpers shared by the leaf sheets and the billboards: flat albedo and normal passes, no lighting."""
import bpy
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def mesh(name, verts, faces, colors=None, uvs=None, normals=None, mats=(), mat_idx=None):
    """faces: list of int arrays (n, 3|4). colors and normals per vertex, uvs per corner, in face order."""
    me = bpy.data.meshes.new(name)
    verts = np.asarray(verts, np.float32)
    loops = np.concatenate([f.ravel() for f in faces]).astype(np.int32)
    sizes = np.concatenate([np.full(len(f), f.shape[1], np.int32) for f in faces])
    me.vertices.add(len(verts)); me.vertices.foreach_set("co", verts.ravel())
    me.loops.add(len(loops)); me.loops.foreach_set("vertex_index", loops)
    me.polygons.add(len(sizes))
    me.polygons.foreach_set("loop_start", np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int32))
    if uvs is not None:
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.asarray(uvs, np.float32).ravel())
    if colors is not None:
        c = np.c_[np.asarray(colors, np.float32), np.ones(len(verts), np.float32)]
        me.color_attributes.new("Col", "FLOAT_COLOR", "POINT").data.foreach_set("color", c.ravel())
    for m in mats:
        me.materials.append(m)
    if mat_idx is not None:
        me.polygons.foreach_set("material_index", np.asarray(mat_idx, np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(len(sizes), bool))
    me.update(calc_edges=True)
    me.validate()
    if normals is not None:
        me.normals_split_custom_set_from_vertices(np.asarray(normals, np.float32))
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def setup(width, height, samples):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = False
    sc.cycles.use_adaptive_sampling = False
    sc.cycles.max_bounces = 0
    sc.cycles.transparent_max_bounces = 128
    sc.cycles.pixel_filter_type = "BOX"
    sc.render.film_transparent = True
    sc.render.resolution_x, sc.render.resolution_y = width, height
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.render.image_settings.color_mode = "RGBA"
    sc.render.image_settings.color_depth = "32"
    sc.view_settings.view_transform = "Raw"
    cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
    cam.data.type = "ORTHO"
    sc.collection.objects.link(cam)
    sc.camera = cam
    return cam


def render(path="/tmp/_pass.exr"):
    bpy.context.scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(path, check_existing=False)
    im.colorspace_settings.name = "Non-Color"
    w, h = im.size
    a = np.empty(w * h * 4, np.float32)
    im.pixels.foreach_get(a)
    bpy.data.images.remove(im)
    return a.reshape(h, w, 4)[::-1].copy()                 # row 0 on top, premultiplied


def halve(a):
    h, w = a.shape[:2]
    return a.reshape(h // 2, 2, w // 2, 2, -1).mean((1, 3))


def srgb(a):
    a = np.clip(a, 0, 1)
    return np.where(a <= .0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - .055)


def linear(a):
    a = np.asarray(a, np.float32)
    return np.where(a <= .04045, a / 12.92, ((a + .055) / 1.055) ** 2.4)


def bleed(rgb, alpha, lo=.3, flat=None):
    """Spreads the nearest opaque colour under the transparent area, so mipmaps get no halo."""
    d, i = distance_transform_edt(alpha < lo, return_indices=True)
    far = rgb[alpha >= .5].mean(0) if flat is None else np.asarray(flat, np.float32)
    k = np.clip((d - 8) / 16, 0, 1)[..., None]
    return np.where((alpha < lo)[..., None], rgb[i[0], i[1]] * (1 - k) + far * k, rgb)


def finish(col, nrm, name, gain=1.0):
    """Premultiplied linear colour + encoded normal passes to <name>_albedo.png (RGBA) and <name>_normal.png."""
    a = np.clip(col[..., 3], 0, 1)
    k = np.maximum(a, 1e-4)[..., None]
    rgb = bleed(srgb(col[..., :3] / k), a)
    n = nrm[..., :3] / np.maximum(nrm[..., 3:4], 1e-4) * 2 - 1
    n = bleed(n, a, flat=(0, 0, 1))
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-4)
    a = np.clip((a - .5) * gain + .5, 0, 1) if gain != 1 else a
    a[col[..., 3] < .02] = 0
    u8 = lambda v: np.clip(v * 255 + .5, 0, 255).astype(np.uint8)
    Image.fromarray(np.dstack([u8(rgb), u8(a)])).save(f"{name}_albedo.png", optimize=True)
    Image.fromarray(u8(n * .5 + .5)).save(f"{name}_normal.png", optimize=True)
    return float((a > .5).mean())
