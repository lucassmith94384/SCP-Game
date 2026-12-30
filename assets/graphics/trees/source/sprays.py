"""Models real twigs, needles and leaves and renders them flat to the 1K leaf sheets (albedo + alpha, normal).

Sheet layout, same for every species: A = left half (long spray), B = top right, C = bottom right. Every spray
starts at the bottom centre of its cell and grows up. python sprays.py [species ...]
"""
import sys
from pathlib import Path
import numpy as np
import bpy
import cyc

OUT = Path(__file__).resolve().parent.parent / "textures"
CELLS = [(0, 0, .5, 1.0), (.5, .5, .5, .5), (.5, 0, .5, .5)]      # x, y, width, height


class Sheet:
    def __init__(self, seed):
        self.r = np.random.default_rng(seed)
        self.v, self.f, self.c, self.n = [], [], [], 0

    def add(self, v, f, c):
        self.v.append(v); self.f.append(np.asarray(f) + self.n); self.c.append(c); self.n += len(v)

    def tube(self, pts, r0, r1, col, sides=6):
        pts = np.asarray(pts, float)
        t = np.gradient(pts, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True)
        a = np.cross(t, [0, 0, 1.0]); a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-6)
        b = np.cross(t, a)
        rad = np.linspace(r0, r1, len(pts))[:, None, None]
        th = np.arange(sides) / sides * 2 * np.pi
        v = pts[:, None] + rad * (np.cos(th)[None, :, None] * a[:, None] + np.sin(th)[None, :, None] * b[:, None])
        i = np.arange((len(pts) - 1) * sides).reshape(-1, sides)
        j = np.roll(i, -1, 1)
        self.add(v.reshape(-1, 3), np.stack([i, j, j + sides, i + sides], -1).reshape(-1, 4),
                 np.tile(np.asarray(col) * self.r.uniform(.85, 1.1), (len(pts) * sides, 1)))

    def needles(self, p, d, length, width, col, tip, roll=1.0):
        """Folded blades: p, d (n, 3), length (n,)."""
        n = len(p)
        if not n:
            return
        d = d / np.linalg.norm(d, axis=1, keepdims=True)
        s = np.cross(d, [0, 0, 1.0]); s /= np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-5)
        u = np.cross(s, d)
        a = self.r.normal(0, .7, n)[:, None] * roll
        s, u = s * np.cos(a) + u * np.sin(a), u * np.cos(a) - s * np.sin(a)
        L, w = np.asarray(length)[:, None], width / 2
        mid = p + d * L * .55
        v = np.stack([p, mid + s * w - u * w * .5, p + d * L, mid - s * w - u * w * .5, mid + u * w * .5], 1).reshape(-1, 3)
        k = np.arange(n)[:, None] * 5
        f = np.concatenate([k + [0, 1, 4], k + [1, 2, 4], k + [2, 3, 4], k + [3, 0, 4]])
        base = np.asarray(col) * self.r.uniform(.72, 1.22, (n, 1)) * self.r.uniform(.94, 1.06, (n, 3))
        c = np.stack([base * .75, base, base * .6 + np.asarray(tip) * .4, base, base * 1.12], 1).reshape(-1, 3)
        self.add(v, f, c)


def path(r, p, ang, length, bend=0.0, n=10, wob=.05, z=0.0):
    """In-plane path from p; ang in radians from +y (positive = right); bend = total turn."""
    t = np.linspace(0, 1, n)
    a = ang + bend * t + np.cumsum(r.normal(0, wob, n)) * .35
    step = length / (n - 1)
    q = np.zeros((n, 3))
    q[1:, 0] = np.cumsum(np.sin(a[:-1]) * step)
    q[1:, 1] = np.cumsum(np.cos(a[:-1]) * step)
    q[:, 2] = z * t ** 1.2 * length
    return q + p, a


def at(pts, ang, t):
    k = np.clip(np.asarray(t), 0, 1) * (len(pts) - 1)
    x = np.arange(len(pts))
    return np.stack([np.interp(k, x, pts[:, i]) for i in range(3)], -1), np.interp(k, x, ang)


def twigs(s, cell, first=.05, gap=.045, spread=52, reach=.27, taper=.75, sub_gap=.034, sub=.5, sub_spread=48, levels=2,
          bend=-.35, wob=.05, stem=.0042, headroom=.03):
    """Skeleton: main stem, alternating side twigs, sub twigs. Returns [(points, angles, length, level)]."""
    r = s.r
    x, y, w, h = cell
    base = np.array([x + w / 2, y + .004, 0])
    top = h * .90 - headroom
    main, ma = path(r, base, r.normal(0, .02), top, r.normal(0, .10), 24, .03)
    out = [(main, ma, top, 0)]

    def grow(parent, pa, plen, level, gap, reach, spread):
        d, side = first if level == 1 else gap * .8, r.choice([-1, 1])
        while d < plen * .985:
            t = d / plen
            q, a = at(parent, pa, t)
            if level == 1:
                L = reach * (1 - t) ** taper * (.55 + .45 * min(1, t / .18)) + .018
                L = min(L, (y + h - .012 - q[1] - headroom * .6) / max(np.cos(np.radians(spread) * (1 - .35 * t)), .3))
                L = min(L, (w / 2 - .012) / max(np.sin(np.radians(spread)), .4))
            else:
                L = reach * plen * (1 - t) ** .8 + .010
            L *= r.uniform(.78, 1.12)
            ang = a + side * np.radians(spread * r.uniform(.85, 1.12) * (1 - .35 * t))
            p, pa2 = path(r, q, ang, L, side * bend * r.uniform(.5, 1.3), 9, wob, r.uniform(-.45, .45))
            p[:, 0] = np.clip(p[:, 0], x + .008, x + w - .008)
            p[:, 1] = np.clip(p[:, 1], y + .004, y + h - .010)
            out.append((p, pa2, L, level))
            if level < levels and L > sub_gap * 1.6:
                grow(p, pa2, L, level + 1, sub_gap, sub, sub_spread)
            side = -side
            d += gap * r.uniform(.4, .65)
    grow(main, ma, top, 1, gap * h ** .5, reach * h ** .62, spread)
    return out


def dirs(ang, off, up):
    """Direction at off radians sideways from the in-plane angle, tilted out of the plane by up."""
    return np.stack([np.sin(ang + off) * np.cos(up), np.cos(ang + off) * np.cos(up), np.sin(up)], -1)


def conifer(s, wood, col, tip, length, width, step, ranks, fan, flat, start=(.12, 0, 0), stem=.0042, tipgreen=.25, **tw):
    for cell in CELLS:
        for p, a, L, lv in twigs(s, cell, **tw):
            r0 = stem * [1, .52, .34, .26][lv] * (cell[3] ** .3)
            s.tube(p, r0, r0 * .35, wood)
            n = max(int(L / step), 2)
            t = np.repeat(np.linspace(start[min(lv, 2)], 1, n), ranks) + s.r.uniform(-.5, .5, n * ranks) / n
            t = np.clip(t, 0, 1)
            q, ang = at(p, a, t)
            m = len(t)
            if flat:
                side = np.tile(np.resize([1, -1], ranks), n)
                off = side * np.radians(fan) * s.r.uniform(.75, 1.2, m) * (1 - .6 * t ** 8)
                up = s.r.normal(.12, .22, m)
            else:
                off = np.radians(fan) * s.r.uniform(-1.15, 1.15, m) * (1 - .5 * t ** 8)
                up = np.radians(fan) * s.r.uniform(-.9, 1.1, m)
            ln = length * s.r.uniform(.7, 1.15, m) * (1 - .25 * t ** 6)
            c = np.asarray(col) * (1 - tipgreen * t[:, None] ** 3) + np.asarray(tip) * tipgreen * t[:, None] ** 3
            s.needles(q, dirs(ang, off, up), ln, width, c, tip)


# --- broad leaves -------------------------------------------------------------------------------------------------

def place(s, v, f, c, p, ang, tilt, roll, scale):
    """Local leaf: grows along +y, faces +z."""
    cr, sr, ct, st = np.cos(roll), np.sin(roll), np.cos(tilt), np.sin(tilt)
    v = np.asarray(v) * scale
    v = np.stack([v[:, 0] * cr + v[:, 2] * sr, v[:, 1], v[:, 2] * cr - v[:, 0] * sr], -1)
    v = np.stack([v[:, 0], v[:, 1] * ct - v[:, 2] * st, v[:, 2] * ct + v[:, 1] * st], -1)
    ca, sa = np.cos(ang), np.sin(ang)
    s.add(np.stack([v[:, 0] * ca + v[:, 1] * sa, v[:, 1] * ca - v[:, 0] * sa, v[:, 2]], -1) + p, f, c)


def maple_leaf(r, col):
    n, rings = 120, np.array([.12, .3, .5, .7, .87, 1.0])
    th = np.linspace(-np.pi * .97, np.pi * .97, n)
    lobes = np.radians([0, 47, -47, 104, -104]) + r.normal(0, .05, 5)
    size = np.array([1.0, .88, .88, .50, .50]) * r.uniform(.93, 1.06, 5)
    wid = np.radians([25, 24, 24, 26, 26])
    d = np.abs(th[:, None] - lobes)
    R = np.max(size * np.clip(1 - (d / wid / 1.25) ** 1.25 * .52, 0, 1), 1)
    R = np.maximum(R, .34 * np.clip(1.15 - np.abs(th) / np.pi, .15, 1) + .1)
    R *= 1 + .055 * (2 * np.abs((th * 13) % 1 - .5) - .5)
    near = np.min(d / wid, 1)
    v = [np.zeros((1, 3))]; c = [np.asarray(col)[None] * 1.5]
    for k in rings:
        z = np.minimum(near, 1) * -.09 * k + .10 * k * k * np.cos(2 * th) * .4 - .12 * k ** 3
        v.append(np.stack([np.sin(th) * R * k, np.cos(th) * R * k + .16, z], -1))
        vein = np.clip(1 - near * k * 7, 0, 1)[:, None]
        side = np.clip(np.cos((near * 2.5 + k * 6) * 2 * np.pi), 0, 1)[:, None] ** 6 * .12
        c.append(np.asarray(col) * (.86 + .5 * vein + side + .10 * k))
    v = np.concatenate(v); v[0] = (0, .16, 0)
    i = np.arange(n - 1)
    f = [np.stack([np.zeros(n - 1, int), 1 + i + 1, 1 + i, 1 + i], -1)[:, :3]]
    for k in range(len(rings) - 1):
        a = 1 + k * n + i
        f += [np.stack([a, a + 1, a + n + 1], -1), np.stack([a, a + n + 1, a + n], -1)]
    return v, np.concatenate(f), np.concatenate(c)


def leaflet(r, col, wide=.30):
    n = 26
    t = np.linspace(0, 1, n)
    w = wide * np.sin(np.pi * t ** 1.25) ** .85 * (1 - .35 * t ** 6) + .006
    w *= 1 + .05 * (2 * np.abs((t * 14) % 1 - .5) - .5)
    bend = -.22 * t ** 2
    cols, V, C = [-1, -.5, 0, .5, 1], [], []
    for e in cols:
        ripple = .010 * np.sin((t * 9 - abs(e) * 1.1) * 2 * np.pi) * abs(e)
        V.append(np.stack([w * e, t, bend + abs(e) * w * .38 + ripple], -1))
        vein = np.clip(np.cos((t * 9 - abs(e) * 1.1) * 2 * np.pi), 0, 1)[:, None] ** 8 * .16
        C.append(np.asarray(col) * (np.full((n, 1), 1.42) if e == 0 else .92 + .08 * abs(e) + vein))
    V, C = np.concatenate(V), np.concatenate(C)
    i = np.arange(n - 1)
    f = []
    for k in range(4):
        a = k * n + i
        f += [np.stack([a, a + n, a + n + 1], -1), np.stack([a, a + n + 1, a + 1], -1)]
    return V, np.concatenate(f), C


def jitter(r, col, amt=.16):
    return np.asarray(col) * r.uniform(1 - amt, 1 + amt) * r.uniform(.95, 1.05, 3)


def maple(s):
    r, wood, green = s.r, (.115, .050, .036), (.066, .106, .034)
    for x, y, w, h in CELLS:
        base = np.array([x + w / 2, y + .004, 0])
        main, ma = path(r, base, 0, h * .80, r.normal(0, .1), 20, .05)
        s.tube(main, .0042, .0018, wood)
        stems = [(main, ma, h * .80)]
        for k, d in enumerate(np.linspace(.14 * h, .62 * h, 4 if h > .6 else 2)):
            for sd in (-1, 1):
                q, a = at(main, ma, d / (h * .80))
                L = min(.17, .30 * h) * r.uniform(.75, 1.15) * (1 - .3 * d / h)
                p, pa = path(r, q, a + sd * np.radians(48), L, -sd * .5, 9, .06, r.uniform(-.3, .3))
                s.tube(p, .0026, .0014, wood); stems.append((p, pa, L))
        for p, a, L in stems:
            for d in np.arange(.045, L, .070):
                for sd in (-1, 1):
                    q, an = at(p, a, d / L)
                    sz = r.uniform(.050, .074)
                    ang = an + sd * r.uniform(.7, 1.35)
                    pet, _ = path(r, q, ang, sz * r.uniform(.45, .85), sd * .25, 5, .05, r.uniform(-.2, .9))
                    s.tube(pet, .0011, .0009, (.20, .060, .045), 4)
                    end = pet[-1].copy()
                    end[0] = np.clip(end[0], x + .062, x + w - .062); end[1] = np.clip(end[1], y + .035, y + h - .085)
                    place(s, *maple_leaf(r, jitter(r, green)), end, ang * .75 + r.normal(0, .25), r.normal(-.2, .3), r.normal(0, .4), sz)
            q, an = at(p, a, 1)
            q[1] = min(q[1], y + h - .088); q[0] = np.clip(q[0], x + .062, x + w - .062)
            place(s, *maple_leaf(r, jitter(r, green)), q, an, r.normal(-.1, .2), r.normal(0, .3), r.uniform(.060, .074))


def hickory(s):
    r, wood, green = s.r, (.085, .062, .045), (.062, .098, .031)
    for x, y, w, h in CELLS:
        base = np.array([x + w / 2, y + .004, 0])
        top = h * .66
        main, ma = path(r, base, 0, top, r.normal(0, .12), 18, .05)
        s.tube(main, .0052, .0026, wood)
        n = 9 if h > .6 else 4
        spots = [(t, sd) for t, sd in zip(np.linspace(.12, .97, n), np.resize([1, -1], n))] + [(1, .25), (1, -.35)]
        for t, sd in spots:
            q, a = at(main, ma, t)
            rl = r.uniform(.12, .16) * (1 if h > .6 else .82)
            ang = a + sd * r.uniform(.75, 1.15)
            ra, raa = path(r, q, ang, rl, np.sign(sd) * .55, 10, .03, r.uniform(-.2, .6))
            s.tube(ra, .0018, .0011, (.105, .110, .045), 5)
            col = jitter(r, green)
            for u, e in ((.55, -1), (.57, 1), (.90, -1), (.92, 1), (1, 0)):
                p, pa = at(ra, raa, u)
                size = {.55: .064, .57: .064, .90: .098, .92: .098, 1: .118}[u] * r.uniform(.9, 1.1)
                lang = pa + e * r.uniform(.85, 1.1)
                tipx = p[0] + np.sin(lang) * size
                size *= np.clip(1 - max(tipx - (x + w - .008), (x + .008) - tipx, 0) / size, .4, 1)
                size = min(size, max((y + h - .012 - p[1]) / max(np.cos(lang), .15), .03))
                place(s, *leaflet(r, jitter(r, col, .10)), p, lang, r.normal(-.12, .22), r.normal(0, .35), size)


def spruce(s):
    conifer(s, (.105, .060, .036), (.036, .070, .036), (.066, .115, .078), .0215, .0036, .0034, 4, 44, False,
            gap=.086, spread=50, reach=.33, taper=.62, sub_gap=.062, sub=.46)


def hemlock(s):
    conifer(s, (.100, .062, .040), (.040, .072, .028), (.086, .132, .054), .0165, .0040, .0036, 2, 74, True, start=(.06, 0, 0),
            tipgreen=.5, gap=.068, spread=48, reach=.32, taper=.60, sub_gap=.050, sub=.50, bend=.30, wob=.09, stem=.0032)


def pine(s):
    conifer(s, (.120, .075, .048), (.066, .096, .034), (.105, .135, .055), .062, .0034, .0036, 5, 40, False, start=(.42, .28, .1),
            stem=.0056, gap=.088, spread=46, reach=.27, taper=.5, sub_gap=.075, sub=.42, bend=-.6, wob=.08, headroom=.065)


def redcedar(s):
    conifer(s, (.110, .062, .034), (.044, .074, .027), (.076, .114, .040), .0125, .0066, .0042, 2, 27, True, start=(.05, 0, 0),
            tipgreen=.35, gap=.074, spread=44, reach=.34, taper=.52, sub_gap=.040, sub=.44, sub_spread=42, bend=-.45, stem=.0036)


def yellowcedar(s):
    conifer(s, (.100, .066, .044), (.044, .082, .050), (.078, .124, .078), .0115, .0060, .0042, 2, 24, True, start=(.05, 0, 0),
            tipgreen=.35, gap=.078, spread=36, reach=.37, taper=.42, sub_gap=.042, sub=.46, sub_spread=36, bend=-.60, wob=.10,
            stem=.0034)


SPECIES = dict(sitka_spruce=(spruce, 11), western_hemlock=(hemlock, 12), shore_pine=(pine, 13), western_redcedar=(redcedar, 14),
               yellow_cedar=(yellowcedar, 15), douglas_maple=(maple, 16), shagbark_hickory=(hickory, 17))


def flat_material(kind):
    m = bpy.data.materials.new(kind)
    m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    new = lambda t: nt.nodes.new("ShaderNode" + t)
    out, em = new("OutputMaterial"), new("Emission")
    nt.links.new(em.outputs[0], out.inputs[0])
    if kind == "albedo":
        at_, ao, mx = new("VertexColor"), new("AmbientOcclusion"), new("VectorMath")
        at_.layer_name = "Col"; ao.samples = 6; ao.inputs["Distance"].default_value = .05
        rng = new("MapRange"); rng.inputs[3].default_value = .42; rng.inputs[4].default_value = 1.12
        nt.links.new(ao.outputs["AO"], rng.inputs[0])
        mx.operation = "SCALE"
        nt.links.new(at_.outputs[0], mx.inputs[0]); nt.links.new(rng.outputs[0], mx.inputs["Scale"])
        nt.links.new(mx.outputs[0], em.inputs[0])
    else:
        g, a, n, b = new("NewGeometry"), new("VectorMath"), new("VectorMath"), new("VectorMath")
        a.operation, n.operation, b.operation = "ADD", "NORMALIZE", "MULTIPLY_ADD"
        a.inputs[1].default_value = (0, 0, .55)
        b.inputs[1].default_value = b.inputs[2].default_value = (.5, .5, .5)
        nt.links.new(g.outputs["Normal"], a.inputs[0]); nt.links.new(a.outputs[0], n.inputs[0])
        nt.links.new(n.outputs[0], b.inputs[0]); nt.links.new(b.outputs[0], em.inputs[0])
    return m


def make(name):
    fn, seed = SPECIES[name]
    s = Sheet(seed); fn(s)
    cyc.reset()
    cam = cyc.setup(2048, 2048, 12)
    cam.location, cam.data.ortho_scale = (.5, .5, 5), 1
    three = [f if f.shape[1] == 3 else np.concatenate([f[:, :3], f[:, [0, 2, 3]]]) for f in s.f]
    ob = cyc.mesh(name, np.concatenate(s.v), [np.concatenate(three)], np.concatenate(s.c), mats=[flat_material("albedo")])
    col = cyc.halve(cyc.render())
    ob.data.materials[0] = flat_material("normal")
    nrm = cyc.halve(cyc.render())
    cov = cyc.finish(col, nrm, str(OUT / f"leaves_{name}"), 1.35)
    print(f"{name}: {len(ob.data.polygons)} faces, coverage {cov:.2f}", flush=True)


if __name__ == "__main__":
    for sp in sys.argv[1:] or SPECIES:
        make(sp)
