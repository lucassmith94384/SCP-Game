"""Shared tools for the undergrowth: leaf surfaces with real venation for the sheets, bendable leaf cards, thin stems.

Builds on the tree pack's source folder (cyc, scene, trees, bark, sprays).
"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT.parent / "trees" / "source"))
import bark, cyc, scene, sprays, trees                      # noqa: E402
from trees import UP, TAU, Limb, Part, bend_limb, tube, unit  # noqa: E402,F401

scene.ROOT, scene.TEX = ROOT, ROOT / "textures"
bark.N = 1024
bark.yy, bark.xx = np.mgrid[0:1024, 0:1024].astype(np.float32) / 1024
bark.OUT = scene.TEX


class Sheet(sprays.Sheet):
    """Leaf sheet that also records roughness: set .rough before adding leaves, petals or berries."""
    def __init__(self, seed, rough=.72):
        super().__init__(seed); self.rough, self.g = rough, []

    def add(self, v, f, c):
        super().add(v, f, c); self.g.append(np.full(len(v), self.rough))


# --- leaf surfaces for the sheets: +y is the tip, +z the upper side ------------------------------------------------

def grid_faces(a, b):
    i = (np.arange(a - 1)[:, None] * b + np.arange(b - 1)).ravel()
    return np.stack([i, i + b, i + b + 1, i + 1], -1)


def simple_leaf(r, col, width, back=None, veins=7, slope=.55, curve=1.0, vein=1.35, mid=1.5, quilt=.012, fold=.25, bend=-.15, teeth=0, tooth=.03,
                roll=0.0, na=49, nb=17, mottled=.08, edge=1.0):
    """One blade of length 1. width(t) = half width. slope and curve set how the side veins run to the tip."""
    t = np.linspace(0, 1, na)[:, None]
    e = np.linspace(-1, 1, nb)[None]
    a = np.abs(e)
    w = np.maximum(width(t), .002)
    if teeth:
        w = w * (1 + tooth * (2 * ((t * teeth) % 1) - 1) * a ** 6)
    ph = (t - slope * a ** curve * w / w.max() * .5) * veins
    ridge = np.clip(np.cos(ph * TAU), 0, 1) ** 10 * np.clip(1.15 - a, 0, 1)
    z = a * w * fold + bend * t ** 2 + quilt * np.sin(ph * np.pi) ** 2 * np.sin(np.pi * np.minimum(a * .98 + .02, 1)) - roll * a ** 5 * w
    v = np.stack(np.broadcast_arrays(w * e, t, z), -1).reshape(-1, 3)
    m = np.exp(-(a * w / .012) ** 2)
    k = 1 + (vein - 1) * ridge + (mid - 1) * m
    blot = 1 + mottled * np.sin(t * 9 + r.uniform(0, 6)) * np.cos(e * 3 + r.uniform(0, 6))
    rim = 1 + (edge - 1) * a ** 8
    c = (np.asarray(col)[None, None] * (k * blot * rim)[..., None]).reshape(-1, 3)
    return v, grid_faces(na, nb), c


def palmate_leaf(r, col, angles, sizes, lobe, floor, teeth=11, tooth=.05, double=.5, side=7, vein=1.5, quilt=.02, cone=.05, tip=1.15, base=.16,
                 rings=34, n=420, droop=.10):
    """Lobed blade, lobe length 1, stalk attached at the origin. floor = radius between the lobes, base = notch at the stalk."""
    th = np.linspace(-np.pi, np.pi, n)
    ang = np.radians(np.asarray(angles, float)) + r.normal(0, .025, len(angles))
    size = np.asarray(sizes, float) * r.uniform(.94, 1.05, len(sizes))
    w = np.radians(lobe)
    d = np.abs(th[:, None] - ang)
    prof = np.clip(1 - (d / w) ** tip, 0, 1)
    fl = np.interp(np.abs(th), np.radians([0, 90, 140, 172, 180]), [floor, floor * .92, floor * .75, floor * .42, base])
    R = np.maximum(np.max(fl[:, None] + (size - fl[:, None]) * prof, 1), fl)
    own = np.argmin(d / size, 1)
    da = th - ang[own]
    s = R * np.cos(np.abs(da)) * teeth + np.abs(da) * 2.0    # teeth point toward the lobe tips
    saw = lambda x: 2 * (x % 1) - 1
    R = R * (1 + tooth * saw(s) + tooth * double * saw(s * 2.7)) * (1 - .0)
    q = np.linspace(0, 1, rings)[:, None] ** .8
    rad = q * R[None]
    x, y = np.sin(th)[None] * rad, np.cos(th)[None] * rad
    ax = rad * np.cos(da)[None]; lat = rad * np.abs(np.sin(da))[None]
    m = np.exp(-(lat / (.014 * (1.25 - ax.clip(0, 1)))) ** 2) * (ax > -.05)
    ph = (ax - .85 * lat) * side
    rib = np.clip(np.cos(ph * TAU), 0, 1) ** 9 * np.clip(1.1 - q, 0, 1) ** .5 * (lat > .01)
    fine = np.clip(np.cos((ax + 1.3 * lat) * side * 5 * TAU), 0, 1) ** 6 * .07
    z = quilt * np.sin(ph * np.pi) ** 2 * np.minimum(lat * 12, 1) - .020 * m + cone * rad - droop * rad ** 2 + .05 * np.minimum(lat, .3)
    v = np.stack([x, y, z], -1).reshape(-1, 3)
    k = .90 + (vein - 1) * (m * .9 + rib * .45) + fine + .08 * q
    c = (np.asarray(col)[None, None] * k[..., None]).reshape(-1, 3)
    return v, grid_faces(rings, n)[:, ::-1], c


def ball(s, p, rad, col, squash=1.0, dimple=None, gloss=.35, n=12, shine=.32):
    """Berry with a soft highlight; dimple darkens the crown end."""
    a, b = np.mgrid[0:n + 1, 0:n + 1]
    th, ph = a / n * np.pi, b / n * TAU
    u = np.stack([np.sin(th) * np.cos(ph), np.cos(th), np.sin(th) * np.sin(ph)], -1)
    l = unit(np.array([-.4, .6, .75]))
    k = .72 + .35 * u[..., 2:3].clip(0, 1) + gloss * ((u @ l)[..., None].clip(0, 1) ** 24)
    c = np.asarray(col) * k
    if dimple is not None:
        c = np.where(np.linalg.norm(u - unit(np.asarray(dimple, float)), axis=-1, keepdims=True) < .42, np.asarray(col) * .35, c)
    was, s.rough = s.rough, shine
    s.add((u * rad * [1, squash, 1]).reshape(-1, 3) + p, grid_faces(n + 1, n + 1), c.reshape(-1, 3))
    s.rough = was


def orm_material():
    """R = ambient occlusion, G = roughness from the sheet, B = metallic (none)."""
    import bpy
    m = bpy.data.materials.new("orm"); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    new = lambda t: nt.nodes.new("ShaderNode" + t)
    out, em, ao, at, mix = new("OutputMaterial"), new("Emission"), new("AmbientOcclusion"), new("VertexColor"), new("CombineColor")
    ao.samples = 6; ao.inputs["Distance"].default_value = .05; at.layer_name = "Rough"
    sep = new("SeparateColor")
    nt.links.new(at.outputs[0], sep.inputs[0]); nt.links.new(ao.outputs["AO"], mix.inputs[0]); nt.links.new(sep.outputs[0], mix.inputs[1])
    nt.links.new(mix.outputs[0], em.inputs[0]); nt.links.new(em.outputs[0], out.inputs[0])
    return m


def render_sheet(species, s, size=1024, gain=1.3):
    """Three flat passes of the modelled leaves: albedo + alpha, normal, orm."""
    from PIL import Image
    cyc.reset()
    cam = cyc.setup(size * 2, size * 2, 12 if size == 1024 else 5)
    cam.location, cam.data.ortho_scale = (.5, .5, 5), 1
    three = [f if f.shape[1] == 3 else np.concatenate([f[:, :3], f[:, [0, 2, 3]]]) for f in s.f]
    ob = cyc.mesh(species, np.concatenate(s.v), [np.concatenate(three)], np.concatenate(s.c), mats=[sprays.flat_material("albedo")])
    g = np.concatenate(s.g)
    ob.data.color_attributes.new("Rough", "FLOAT_COLOR", "POINT").data.foreach_set("color", np.c_[g, g, g, np.ones(len(g))].astype(np.float32).ravel())
    col = cyc.halve(cyc.render())
    ob.data.materials[0] = sprays.flat_material("normal"); nrm = cyc.halve(cyc.render())
    ob.data.materials[0] = orm_material(); orm = cyc.halve(cyc.render())
    a = orm[..., 3]
    o = cyc.bleed(orm[..., :3] / np.maximum(a, 1e-4)[..., None], a)
    o[..., 0] = .45 + .55 * o[..., 0]; o[..., 2] = 0
    Image.fromarray(np.clip(o * 255 + .5, 0, 255).astype(np.uint8)).save(scene.TEX / f"leaves_{species}_orm.png", optimize=True)
    return cyc.finish(col, nrm, str(scene.TEX / f"leaves_{species}"), gain)


def save_stem(species, h, c, relief, rough):
    """1K bark set from a height map, the same recipe as the tree bark."""
    from scipy.ndimage import gaussian_filter
    relief *= bark.N / 512
    hs = gaussian_filter(h, 1.0, mode="wrap")
    dx = (np.roll(hs, -1, 1) - np.roll(hs, 1, 1)) * relief; up = (np.roll(hs, 1, 0) - np.roll(hs, -1, 0)) * relief
    n = unit(np.stack([-dx, -up, np.ones_like(h)], -1))
    ao = np.ones_like(h)
    for s, k in ((4, 1.0), (14, .9)):
        ao *= 1 - np.clip(gaussian_filter(h, s, mode="wrap") - h, 0, 1) * k
    ao = np.clip(ao, .2, 1)
    bark.save(c * (.65 + .35 * ao[..., None]), f"bark_{species}_albedo")
    bark.save(n * 127.5 + 127.5, f"bark_{species}_normal")
    bark.save(np.stack([ao * 255, np.clip(rough + .10 * (.5 - h), 0, 1) * 255, np.zeros_like(h)], -1), f"bark_{species}_orm")


# --- plant meshes (Z up, metres) ----------------------------------------------------------------------------------

class Plant:
    """Collects stems and leaf cards. cells: name -> (u0, v0, w, h) in the sheet."""
    def __init__(self, seed, cells, height, radius, soft=.45, tile=.12):
        self.r = np.random.default_rng(seed)
        self.cells, self.H, self.R, self.soft, self.tile = cells, height, radius, soft, tile
        self.stem, self.leaf = Part(), Part()
        self.centre = np.array([0, 0, height * .45])

    def limb(self, l, sides=5, segs=5, tile=None, wraps=1):
        tube(self.stem, l, sides, segs, tile or self.tile, wraps)
        return l

    def card(self, p, d, up, height, cell, nu=2, nv=2, attach=0.0, fold=0.0, droop=0.0, cup=0.0, twist=0.0, soft=None, wide=1.0):
        """Leaf surface: p is where the stalk meets it (at height `attach` in the cell), d its direction, up its upper side.
        droop bends the length down, cup the sides, fold makes a V along the midrib. Front faces are the upper side."""
        u0, v0, w, h = self.cells[cell]
        d = unit(np.asarray(d, float)); s = unit(np.cross(d, up)); n = np.cross(s, d)
        H, W = height, height * w / h * wide
        e = np.linspace(-1, 1, nu + 1)[None]; t = np.linspace(0, 1, nv + 1)[:, None]
        y = (t - attach) * H
        x = np.broadcast_to(e * W / 2, (nv + 1, nu + 1))
        far = np.maximum(t - attach, 0) / max(1 - attach, .01)
        z = np.abs(x) * fold - cup * (x / (W / 2)) ** 2 * W / 2 - droop * H * far ** 2 - droop * H * .5 * np.maximum(attach - t, 0) ** 2
        y = y - abs(droop) * .35 * H * far ** 2
        if twist:
            ct, st = np.cos(twist * t), np.sin(twist * t)
            x, z = x * ct - z * st, x * st + z * ct
        v = p + x[..., None] * s + y[..., None] * d + z[..., None] * n
        nn = unit(np.cross(np.gradient(v, axis=1), np.gradient(v, axis=0)))
        out = unit((v - self.centre) * [1, 1, .8] + UP * .25 * self.H)
        k = self.soft if soft is None else soft
        nn = unit(nn * (1 - k) + out * k + UP * .12)
        uv = np.stack(np.broadcast_arrays(u0 + w * (e + 1) / 2, v0 + h * t), -1)
        self.leaf.add(v.reshape(-1, 3), nn.reshape(-1, 3), uv.reshape(-1, 2), grid_faces(nv + 1, nu + 1)[:, ::-1])

    def build(self):
        parts = dict(bark=self.stem.out(), leaves=self.leaf.out())
        for k, p in parts.items():                           # vertex colour: shade at the foot and the heart of the plant
            v = p["v"]
            t = np.clip(.62 * v[:, 2] / self.H + .55 * np.linalg.norm(v[:, :2], axis=1) / self.R, 0, 1)
            p["ao"] = (.40 if k == "leaves" else .45) + (.60 if k == "leaves" else .45) * t * t * (3 - 2 * t)
        return parts, self.stem.tris() + self.leaf.tris()


def azimuth(a, pitch=0.0):
    return np.array([np.cos(a) * np.cos(pitch), np.sin(a) * np.cos(pitch), np.sin(pitch)])


def upper(d, r=None, wob=0.0):
    """The upward direction square to d, with some randomness: how a leaf turns its face to the light."""
    n = UP + (r.normal(0, wob, 3) if r is not None else 0)
    n = n - d * (n @ d)
    return unit(n) if np.linalg.norm(n) > .05 else unit(np.cross(d, [0, 1.0, 0]))


# --- shared pieces ------------------------------------------------------------------------------------------------

def main_twig(s, cell, reach=.90, wob=.05, r0=.0038, r1=.0014, wood=(.1, .07, .04), n=22, lean=.0):
    """Centre twig of a spray that wobbles but stays in the middle of its cell."""
    x, y, w, h = cell
    p, a = sprays.path(s.r, np.array([x + w / 2, y + .002, 0]), 0, h * reach, 0, n, wob)
    t = np.linspace(0, 1, n)
    p[:, 0] -= (p[-1, 0] - x - w / 2) * t * (1 - lean); p[:, 1] = y + .002 + (p[:, 1] - y - .002) * (h * reach) / (p[-1, 1] - y)
    g = np.gradient(p, axis=0); a = np.arctan2(g[:, 0], g[:, 1])
    s.tube(p, r0, r1, wood)
    return p, a, h * reach


def leafy(s, cell, pts, ang, L, gap, size, leaf, spread=58, start=.10, opposite=False, tilt=(-.15, .3), roll=(0, .35), stalk=.10, wood=(.1, .07, .04), taper=.35, end=True, flip=0.0):
    """Leaves along a twig in the sheet. leaf() returns a fresh blade; stays inside the cell."""
    r = s.r; x, y, w, h = cell
    def put(q, a, sz):
        a = (a + np.pi) % TAU - np.pi
        tip = q + np.array([np.sin(a), np.cos(a), 0]) * sz * 1.05
        over = max(tip[0] - (x + w - .006), x + .006 - tip[0], tip[1] - (y + h - .006), y + .004 - tip[1], 0)
        sz2 = max(sz - over * 1.15, sz * .35)
        pet, _ = sprays.path(r, q, a, sz2 * stalk, 0, 3, .02, .4)
        s.tube(pet, .0016, .0012, wood, 4)
        rl = r.normal(*roll) + (np.pi if r.random() < flip else 0)
        v, f, c = leaf(rl != 0 and abs(rl) > 2)
        sprays.place(s, v, f, c, pet[-1] + [0, 0, r.uniform(0, .012)], a + r.normal(0, .10), r.normal(*tilt), rl if abs(rl) < 2 else rl - np.pi, sz2 * (1 - stalk))
    d, side = start * L, r.choice([-1, 1])
    while d < L * .97:
        u = d / L
        q, a = sprays.at(pts, ang, u)
        sz = size * (1 - taper * abs(u - .45) * 1.6) * r.uniform(.82, 1.12)
        for sd in ((-1, 1) if opposite else (side,)):
            put(q, a + sd * np.radians(spread) * r.uniform(.85, 1.15) * (1 - .3 * u), sz)
        side = -side
        d += gap * r.uniform(.85, 1.15)
    if end:
        q, a = sprays.at(pts, ang, 1)
        put(q, a + r.normal(0, .15), size * r.uniform(.8, 1))


def twig_bark(seed, dark, mid, light, streak=26, along=3, pits=0, pit_col=None, peel=0.0, peel_col=None, relief=3.0, rough=.7, rings=0):
    """Young bark: fine lengthwise streaks, optional lenticels and peeling patches."""
    b = bark
    h = b.norm(b.noise(seed, streak, along, 1.7)) * .5 + b.norm(b.noise(seed + 1, 9, 5, 1.8)) * .3
    if rings:
        h += b.smooth(np.cos(b.yy * TAU * rings), .9, 1) * .35
    t = b.norm(b.noise(seed + 2, 6, 3, 1.6)) * .55 + h * .45
    c = b.ramp(t, [(0, dark), (.5, mid), (1, light)])
    if peel:
        m = b.smooth(b.noise(seed + 3, 7, 3, 1.5), 1.4 - 2 * peel, 1.9 - 2 * peel)
        c = b.mix(c, peel_col, m); h = h + m * .35 * b.norm(b.noise(seed + 4, 30, 6, 1.6))
    if pits:
        _, v, ox, oy = b.cells(seed + 5, pits, pits, .95)
        m = np.exp(-((ox / .20) ** 2 + (oy / .30) ** 2)) * (v > .45)
        h = h + m * .45; c = b.mix(c, pit_col, np.clip(m * 1.2, 0, 1))
    return b.norm(h, .5, 99.5), c, relief, rough


# --- growth habits ------------------------------------------------------------------------------------------------

def shrub(P, stems, r0, lean, kids, kid_len, cells, lift=.15, wob=.06, kid_ang=.9, first=.30, per=4, size=.3, card_ang=.85, droop=.10, fold=.08, base=.06, face=.30, flat=.35,
          sides=4, segs=5, tip_cards=2, length=(.75, 1.05), crown=0.0):
    """Many-stemmed shrub: stems > side branches > leafy sprays. Returns the limbs, for fruit and flowers."""
    r = P.r; out = []; ph = r.uniform(0, TAU)
    names, prob = zip(*cells)
    for i in range(stems):
        a = ph + i * 2.4 + r.normal(0, .3)
        g = lean[0] + (lean[1] - lean[0]) * ((i + .5) / stems) ** .8 * r.uniform(.85, 1.15)
        p = azimuth(a) * base * r.uniform(.3, 1.2) - UP * .05
        l = P.limb(bend_limb(r, p, azimuth(a) * np.sin(g) + UP * np.cos(g), P.H * (1 + .15 * g) * r.uniform(*length), r0 * r.uniform(.75, 1.15), r0 * .28, 9, 0, lift, wob), sides, segs)
        out.append(l)
        for k in range(kids + 1):
            last = k == kids
            if last:
                kl, n = l, tip_cards + 1
            else:
                q, d, rad = l.at(first + (.94 - first) * (k + r.uniform(.15, .85)) / kids)
                kd = trees.spread_dirs(r, d, 1, kid_ang, flat=flat)[0]
                kd = unit(kd + unit(q - P.centre * [1, 1, .6]) * .45 + UP * .12)
                K = kid_len * (1.25 - .65 * k / kids) * r.uniform(.75, 1.2)
                kl, n = P.limb(bend_limb(r, q, kd, K, rad * .62, .0014, 5, 0, crown, wob * 1.3, 2), 3, 2), per
                out.append(kl)
            for j in range(n):
                v = 1.0 if j == n - 1 else (.25 + .65 * (j + r.uniform(.1, .9)) / n if not last else .80 + .15 * j / n)
                q, d, _ = kl.at(v)
                dd = d if j == n - 1 else trees.side_dir(d, upper(d, r, face), 1 if j % 2 else -1, card_ang * r.uniform(.8, 1.15))
                dd = unit(dd + UP * r.normal(.02, .12))
                c = names[r.choice(len(names), p=np.array(prob) / sum(prob))]
                P.card(q - dd * .01, dd, upper(dd, r, face), size * P.cells[c][3] * r.uniform(.85, 1.15), c, 2, 2 if P.cells[c][3] > .6 else 1, fold=fold, twist=r.normal(0, .25), droop=droop * r.uniform(.4, 1.6))
    return out


def canes(P, stems, r0, lean, leaves, blade, names, attach, stalk=.8, first=.30, base=.10, wob=.06, lift=.25, sides=4, segs=5, droop=.18, cup=.08, tilt=(.15, -.10, -.35), stalk_pitch=(1.0, .55, .10),
          wob_leaf=.18, stalk_r=.0018, length=(.7, 1.05), fold=.05, grid=(3, 3)):
    """Upright canes with large single leaves in a spiral, each on its own stalk. tilt and stalk_pitch run from the top leaf down."""
    r = P.r; out = []; ph = r.uniform(0, TAU)
    for i in range(stems):
        a = ph + i * 2.4 + r.normal(0, .3)
        g = r.uniform(*lean)
        foot = azimuth(a) * base * (i / stems) ** .5 * r.uniform(.8, 1.2) - UP * .05
        l = P.limb(bend_limb(r, foot, azimuth(a) * np.sin(g) + UP * np.cos(g), P.H * r.uniform(*length), r0 * r.uniform(.8, 1.1), r0 * .42, 9, 0, lift * g, wob), sides, segs)
        out.append(l)
        for k in range(leaves):
            t = k / max(leaves - 1, 1)
            q, d, _ = l.at(np.clip(1 - (1 - first) * t * r.uniform(.95, 1.03), .1, 1))
            b = a + k * 2.40 + r.normal(0, .22)
            size = blade * np.interp(t, [0, .15, .5, 1], [.58, .88, 1.04, .86]) * r.uniform(.85, 1.12)
            pt = P.limb(bend_limb(r, q, azimuth(b, np.interp(t, [0, .5, 1], stalk_pitch) + r.normal(0, .1)), size * stalk * np.interp(t, [0, .4, 1], [.55, .95, 1.1]), stalk_r * 1.15, stalk_r * .8, 5, .15, 0, .05, 2), 3, 2)
            e, _, _ = pt.at(1)
            o = unit(azimuth(b) + UP * np.interp(t, [0, .5, 1], tilt) + r.normal(0, .08, 3))
            P.card(e, o, upper(o, r, wob_leaf), size / .93, names[r.integers(len(names))], *grid, attach, droop=droop * r.uniform(.6, 1.4), cup=cup, fold=fold)
    return out


def bristles(P, l, width, cell, piece=.22, planes=2, start=0.0):
    """Spines along a stem: flat ribbons through its axis, so they stand out on both sides from every angle."""
    n = max(1, int(round(l.length * (1 - start) / piece)))
    for i in range(n):
        a, _, _ = l.at(start + (1 - start) * i / n); b, _, _ = l.at(start + (1 - start) * (i + 1) / n)
        d = b - a; L = np.linalg.norm(d)
        s = unit(np.cross(unit(d), [.3, .2, 1.0])); t = np.cross(unit(d), s)
        w, h = P.cells[cell][2:]
        for k in range(planes):
            g = np.pi * k / planes + .4
            P.card(a, d, s * np.cos(g) + t * np.sin(g), L, cell, 1, 1, wide=width / (L * w / h), soft=.3)


def standing(P, p, d, height, cell, planes=3, wide=1.0):
    """Upright cluster (berries, flowers): crossed cards around its axis."""
    d = unit(np.asarray(d, float)); s = unit(np.cross(d, [.2, 1, .1])); t = np.cross(d, s)
    for k in range(planes):
        g = np.pi * k / planes
        P.card(p, d, s * np.cos(g) + t * np.sin(g), height, cell, 2, 1, cup=.12, wide=wide, soft=.55)


# --- ferns --------------------------------------------------------------------------------------------------------

def frond(P, p, az, pitch, length, cell, arch=1.2, late=1.6, nu=4, nv=9, fold=.12, sway=0.0, twist=0.0, wide=1.0, hang=.10, stipe=.16, r0=.0028, soft=.30):
    """A frond as a curved strip. It leaves at `pitch` and bends down by `arch` radians toward the tip; late > 1 keeps the lower part straight.
    fold lifts the leaflets into a shallow V, hang lets their ends droop. The bare stalk also gets a round stem."""
    u0, v0, w, h = P.cells[cell]
    W = length * w / h * wide
    fine = np.linspace(0, 1, 60)
    pit = pitch - arch * fine ** late
    a = az + sway * fine ** 1.5
    d = np.stack([np.cos(a) * np.cos(pit), np.sin(a) * np.cos(pit), np.sin(pit)], -1)
    c = p + np.concatenate([[np.zeros(3)], np.cumsum((d[1:] + d[:-1]) / 2, 0)]) * length / 59
    t = np.linspace(0, 1, nv + 1)
    at = lambda q: np.stack([np.interp(t, fine, q[:, i]) for i in range(3)], -1)
    C, D = at(c), unit(at(d))
    side = np.stack([np.sin(a), -np.cos(a), np.zeros_like(a)], -1)
    S = unit(at(side)); N = np.cross(S, D)
    g = twist * t[:, None]
    S, N = S * np.cos(g) + N * np.sin(g), N * np.cos(g) - S * np.sin(g)
    e = np.linspace(-1, 1, nu + 1)[None]
    z = (np.abs(e) * fold - e ** 2 * (hang + fold * .5)) * W / 2
    v = C[:, None] + (e * W / 2)[..., None] * S[:, None] + z[..., None] * N[:, None]
    nn = unit(np.cross(np.gradient(v, axis=1), np.gradient(v, axis=0)))
    out = unit((v - P.centre * [1, 1, .4]) * [1, 1, .6] + UP * .4 * P.H)
    nn = unit(nn * (1 - soft) + out * soft + UP * .15)
    uv = np.stack(np.broadcast_arrays(u0 + w * (e + 1) / 2, v0 + h * t[:, None]), -1)
    P.leaf.add(v.reshape(-1, 3), nn.reshape(-1, 3), uv.reshape(-1, 2), grid_faces(nv + 1, nu + 1)[:, ::-1])
    if stipe:
        k = max(int(stipe * 60), 4)
        P.limb(Limb(c[:k + 1], np.linspace(r0, r0 * .7, k + 1)), 3, 2)


def scales(s, pts, ang, n, length, width, col, tip, spread=.9, u=(0, 1)):
    """Chaffy brown scales along a stalk."""
    r = s.r; t = r.uniform(*u, n)
    q, a = sprays.at(pts, ang, t)
    was, s.rough = s.rough, .9
    s.needles(q + np.c_[np.zeros((n, 2)), np.full(n, .004)], sprays.dirs(a + r.choice([-1, 1], n) * r.uniform(.15, spread, n), 0, r.uniform(-.1, .5, n)), length * r.uniform(.6, 1.2, n), width, col, tip)
    s.rough = was


def fiddlehead(s, cell, col, scale_col, turns=1.6, thick=.0085):
    """Unopened frond: a shaggy stalk that ends in a tight spiral."""
    x, y, w, h = cell; R = w * .30
    a = np.linspace(0, turns * TAU, 70)
    rad = R * (1 - a / a[-1]) ** .8 + .004
    cx, cy = x + w * .52, y + h - R - .02
    curl = np.stack([cx - rad * np.cos(a), cy + rad * np.sin(a), a * .0012], -1)
    foot = np.stack([np.linspace(x + w * .42, curl[0, 0], 14), np.linspace(y, curl[0, 1], 14), np.zeros(14)], -1)
    p = np.concatenate([foot[:-1], curl])
    s.tube(p, thick, thick * .45, col, 8)
    g = np.gradient(p, axis=0); ang = np.arctan2(g[:, 0], g[:, 1])
    scales(s, p, ang, 260, .012, .0032, scale_col, np.array(scale_col) * 1.6, 1.1, (0, .16))
    scales(s, p, ang, 420, .013, .0034, scale_col, np.array(scale_col) * 1.6, 1.1)
