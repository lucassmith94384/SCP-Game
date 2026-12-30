"""Grows the trees: a skeleton per tree, then LOD0 and LOD1 meshes from that same skeleton (Z up, metres).

A mesh is {"bark": part, "leaves": part}; a part has verts, normals, uvs (per vertex) and quads.
"""
import numpy as np

TAU = 2 * np.pi
UP = np.array([0, 0, 1.0])


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


class Part:
    def __init__(self):
        self.v, self.n, self.uv, self.q, self.k = [], [], [], [], 0

    def add(self, v, n, uv, q):
        self.v.append(v); self.n.append(n); self.uv.append(uv); self.q.append(q + self.k); self.k += len(v)

    def out(self):
        c = lambda a, w: np.concatenate(a) if a else np.zeros((0, w))
        return dict(v=c(self.v, 3), n=unit(c(self.n, 3)), uv=c(self.uv, 2), q=c(self.q, 4).astype(np.int32))

    def tris(self):
        return 2 * sum(len(q) for q in self.q)


class Limb:
    """Centre line with radius. dist = metres along it."""
    def __init__(self, pts, rad, level=0):
        self.p, self.r, self.level = np.asarray(pts, float), np.asarray(rad, float), level
        self.s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.p, axis=0), axis=1))]
        self.t = unit(np.gradient(self.p, axis=0))

    @property
    def length(self):
        return self.s[-1]

    def at(self, u):
        d = np.clip(u, 0, 1) * self.length
        f = lambda a: np.array([np.interp(d, self.s, a[:, i]) for i in range(3)])
        return f(self.p), unit(f(self.t)), float(np.interp(d, self.s, self.r))


def tube(part, limb, sides, segs, tile, wraps, flare=None, spacing=None):
    """tile = metres of bark per texture repeat; wraps = repeats around the limb."""
    u = np.linspace(0, 1, segs + 1) if spacing is None else spacing
    P = np.array([limb.at(x)[0] for x in u]); T = np.array([limb.at(x)[1] for x in u]); R = np.array([limb.at(x)[2] for x in u])
    ref = np.array([1.0, 0, 0]) if abs(T[0][2]) > .7 else UP
    A = []
    for t in T:                                              # carried along, so the tube does not twist
        ref = unit(ref - t * (ref @ t)); A.append(ref)
    A = np.array(A); B = np.cross(T, A)
    th = np.linspace(0, TAU, sides + 1)
    rad = R[:, None] * np.ones(sides + 1)
    if flare is not None:
        rad = rad * flare(P[:, 2:3], th[None])
        rad[:, -1] = rad[:, 0]
    d = np.cos(th)[None, :, None] * A[:, None] + np.sin(th)[None, :, None] * B[:, None]
    v = P[:, None] + rad[..., None] * d
    g1 = np.gradient(v, axis=0)
    g0 = np.roll(v[:, :-1], -1, 1) - np.roll(v[:, :-1], 1, 1)
    n = np.cross(np.concatenate([g0, g0[:, :1]], 1), g1)
    n = np.where((n * d).sum(-1, keepdims=True) < 0, -n, n)
    n = np.where(np.linalg.norm(n, axis=-1, keepdims=True) < 1e-9, d, n)
    seg = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1)]
    vv = np.cumsum(seg / np.clip(TAU * R / wraps, tile * .22, tile * 1.15))
    uv = np.stack(np.broadcast_arrays(th[None] / TAU * wraps, vv[:, None]), -1)
    k = sides + 1
    i = (np.arange(segs)[:, None] * k + np.arange(sides)).ravel()
    part.add(v.reshape(-1, 3), n.reshape(-1, 3), uv.reshape(-1, 2), np.stack([i, i + 1, i + k + 1, i + k], -1))


# u0, v0 (bottom), width, height in the leaf sheet; v grows upward
CELL = {"A": (.004, 0, .492, .985), "B": (.504, .5, .492, .492), "C": (.504, 0, .492, .492)}


def card(part, p, d, up, length, cell, nl=2, fold=.18, droop=.12, crown=None, width=None, soft=.65, base=.0):
    """Leaf spray: strip of nl segments, folded along its midrib. crown(points) gives the outward shading normal."""
    d = unit(np.asarray(d, float)); s = unit(np.cross(d, up)); n = np.cross(s, d)
    u0, v0, w, h = CELL[cell]
    W = (width or length * w / h) / 2
    t = np.linspace(0, 1, nl + 1)[:, None]
    mid = p + d * t * length - UP * droop * length * t ** 2
    v, uv = [], []
    for e in (-1, 0, 1):
        v.append(mid + s * W * e - n * abs(e) * W * fold)
        uv.append(np.c_[np.full(nl + 1, u0 + w * (e + 1) / 2), v0 + h * (base + (1 - base) * t[:, 0])])
    v = np.concatenate(v); uv = np.concatenate(uv)
    face = np.where(n[2] < 0, -1, 1) * n
    nn = unit(np.broadcast_to(face, v.shape) * (1 - soft) + crown(v) * soft)
    i = np.arange(nl); k = nl + 1
    q = np.concatenate([np.stack([i + a * k, i + (a + 1) * k, i + 1 + (a + 1) * k, i + 1 + a * k], -1) for a in (0, 1)])
    part.add(v, nn, uv, q)


def bend_limb(r, p, d, length, r0, r1, n=7, sag=0.0, lift=0.0, wob=.05, level=1):
    """Walks out from p along d. sag bends it down, lift turns the outer half up again."""
    d = unit(np.asarray(d, float)); pts = [np.asarray(p, float)]
    st = length / (n - 1)
    drift = np.zeros(3)
    for i in range(1, n):
        t = i / (n - 1)
        drift = drift * .6 + r.normal(0, wob, 3)
        d = unit(d + UP * ((-sag * (1 - t) if sag > 0 else -sag) + lift * t) / (n - 1) * 2 + drift * .7)
        pts.append(pts[-1] + d * st)
    return Limb(pts, np.linspace(r0, r1, n), level)


def trunk(r, H, R, lean=(0, 0), wob=.012, top=.02, n=22, power=.85, below=.6, kink=0):
    """Tapered stem from below the ground to the leader."""
    t = np.linspace(0, 1, n)
    x = np.zeros((n, 3)); x[:, 2] = -below + (H + below) * t
    z = np.clip(x[:, 2] / H, 0, 1)
    for a in range(2):
        w = np.cumsum(np.cumsum(r.normal(0, 1, n))); w = w - w[0] - (w[-1] - w[0]) * t
        x[:, a] = lean[a] * H * (z ** 1.5 if not kink else np.sin(z * np.pi / 2) ** 1.4) + w / np.abs(w).max() * wob * H * np.minimum(z * 3, 1)
        if kink:
            x[:, a] += np.sin(z * r.uniform(5, 8) + r.uniform(0, 6)) * kink * H * z ** .8
    return Limb(x, R * np.maximum(1 - z, 0) ** power + top * np.minimum(1, H / 20))


def flare_fn(r, amount, height, lobes):
    ph = r.uniform(0, TAU, 3)
    def f(z, th):
        w = np.exp(-np.maximum(z, -.2) / height)
        ridge = .55 + .45 * np.cos(lobes * th + ph[0]) + .30 * np.cos((lobes + 2) * th + ph[1])
        return 1 + amount * w * np.maximum(ridge, .05) + .035 * np.cos(3 * th + ph[2])
    return f


class Tree:
    """trunks, limbs with their sprays; build() turns it into LOD0 or LOD1."""
    def __init__(self, seed, tile, flare=(.55, .7, 5)):
        self.r = np.random.default_rng(seed)
        self.tile, self.flare_args = tile, flare
        self.trunks, self.limbs, self.sprays, self.far = [], [], [], []
        self.trunk_sides, self.trunk_segs, self.wraps, self.centre, self.squash = 14, 18, 2, None, .5
        self.limb_sides = {1: 5, 2: 4, 3: 3}
        self.limb_segs = {1: 4, 2: 3, 3: 2}
        self.lod1_limbs = 0

    def spray(self, p, d, up, length, cell="A", nl=2, droop=.12, fold=.18, width=None, soft=.65, base=0.0):
        self.sprays.append(dict(p=p, d=d, up=up, length=length, cell=cell, nl=nl, droop=droop, fold=fold, width=width, soft=soft, base=base))

    def far_spray(self, p, d, up, length, cell="A", nl=2, droop=.12, fold=.25, width=None, soft=.75, base=0.0):
        self.far.append(dict(p=p, d=d, up=up, length=length, cell=cell, nl=nl, droop=droop, fold=fold, width=width, soft=soft, base=base))

    def crown_normal(self, v):
        if self.centre is not None:                          # round crown: away from the crown centre
            return unit((v - self.centre) * [1, 1, 1.0 / max(self.squash, .1) * .6] + UP * .3)
        ax = np.array([np.interp(v[:, 2], self.trunks[0].p[:, 2], self.trunks[0].p[:, i]) for i in (0, 1)]).T
        o = np.c_[v[:, :2] - ax, np.zeros(len(v))]
        return unit(unit(o) * np.minimum(np.linalg.norm(o, axis=1, keepdims=True), 1) + UP * self.squash)

    def build(self, lod):
        bark, leaves = Part(), Part()
        r = np.random.default_rng(1)
        for i, tr in enumerate(self.trunks):
            fl = flare_fn(np.random.default_rng(7 + i), *self.flare_args)
            sides, segs = (self.trunk_sides, self.trunk_segs) if lod == 0 else (6, 6)
            t = np.linspace(0, 1, segs + 1)
            tube(bark, tr, sides, segs, self.tile, self.wraps, fl, t ** (1.7 if lod == 0 else 1.45))
        if lod == 0:
            for l in self.limbs:
                tube(bark, l, self.limb_sides[l.level], self.limb_segs[l.level], self.tile, 1)
        elif self.lod1_limbs:
            for l in sorted(self.limbs, key=lambda l: -l.r[0] * l.length)[:self.lod1_limbs]:
                tube(bark, l, 3, 2, self.tile, 1)
        for c in (self.sprays if lod == 0 else self.far):
            card(leaves, crown=self.crown_normal, **c)
        parts = dict(bark=bark.out(), leaves=leaves.out())
        for p in parts.values():
            p["ao"] = self.occlusion(p["v"], p is parts["bark"])
        return parts, bark.tris() + leaves.tris()

    def occlusion(self, v, bark):
        """Cheap crown shadowing for the vertex colour: dark near the stem, light at the outside and the top."""
        tip = np.array([s["p"] + unit(np.asarray(s["d"], float)) * s["length"] * .8 for s in self.sprays])
        if self.centre is not None:
            size = np.percentile(np.abs(tip - self.centre), 90, axis=0) + .2
            q = np.linalg.norm((v - self.centre) / size, axis=1) / 1.35
            low = v[:, 2] < self.centre[2] - size[2] * 1.05
        else:
            ax = lambda z: np.array([np.interp(z, self.trunks[0].p[:, 2], self.trunks[0].p[:, i]) for i in (0, 1)]).T
            rad = np.linalg.norm(tip[:, :2] - ax(tip[:, 2]), axis=1)
            edges = np.linspace(tip[:, 2].min(), tip[:, 2].max(), 13)
            mid = (edges[1:] + edges[:-1]) / 2
            env = np.array([np.percentile(rad[(tip[:, 2] >= a) & (tip[:, 2] <= b)], 85) if ((tip[:, 2] >= a) & (tip[:, 2] <= b)).any() else .3
                            for a, b in zip(edges, edges[1:])])
            q = np.linalg.norm(v[:, :2] - ax(v[:, 2]), axis=1) / np.maximum(np.interp(v[:, 2], mid, env), .25)
            low = v[:, 2] < edges[0]
        t = np.clip((q - .10) / .80, 0, 1)
        ao = .38 + .62 * t * t * (3 - 2 * t)
        if bark:
            ao = np.where(low, .85, .45 + .4 * t) * (.55 + .45 * np.clip((v[:, 2] + .1) / .7, 0, 1))
        return ao


# --- conifers -----------------------------------------------------------------------------------------------------

def side_dir(d, up, side, ang):
    s = np.cross(d, up) * side
    return unit(d * np.cos(ang) + s * np.sin(ang))


def conifer(seed, H, R, crown0, spread, gap, per, pitch=(-.1, .5), sag=.25, lift=.25, profile=.8, tile=1.4, sprays=9, size=.50, smax=1.9,
            hang=.12, vary=.18, stubs=10, lean=(0, 0), wob=.010, flare=(.5, .8, 5), limb_wob=.05, wraps=2, thin=0.0, kink=0,
            low=.55, top_droop=0, spray_ang=52, roll=.35, far_len=1.0, far_w=1.25, sides=14, segs=18, soft=.65, squash=.5, vertical=0.0, power=.85, fat=1.0):
    """crown0: height of the lowest live branch. spread: longest branch. gap, per: metres between whorls, branches in each.
    pitch: branch angle above horizontal at the crown base and at the top. profile: crown outline exponent."""
    T = Tree(seed, tile, flare); r = T.r
    T.trunk_sides, T.trunk_segs, T.wraps, T.squash = sides, segs, wraps, squash
    tr = trunk(r, H, R, lean, wob, power=power, kink=kink)
    if top_droop:                                            # nodding leader of the hemlocks and cedars
        z = np.clip((tr.p[:, 2] / H - .90) / .10, 0, 1) ** 1.6
        a = r.uniform(0, TAU)
        tr.p += np.outer(z, [np.cos(a) * top_droop, np.sin(a) * top_droop, -top_droop * .55])
        tr = Limb(tr.p, tr.r)
    T.trunks = [tr]
    below = -tr.p[0][2]
    def on(z):
        return tr.at(np.interp(z, tr.p[:, 2], tr.s) / tr.length)
    z, phase = crown0, r.uniform(0, TAU)
    ztop = H * .985
    while z < ztop:
        t = (z - crown0) / (ztop - crown0)
        n = max(4, int(round(per * (1 - .15 * t))))
        for k in range(n):
            if r.random() < thin * (1 - t):
                continue
            zz = z + r.uniform(-.45, .45) * gap
            tt = np.clip((zz - crown0) / (ztop - crown0), 0, 1)
            shape = (low + (1 - low) * min(1, tt / .16)) * (1 - tt) ** profile
            L = max(spread * shape * r.uniform(1 - vary * 1.6, 1 + vary), .30 + .016 * H * (1 - tt))
            q, _, rad = on(min(zz, ztop))
            a = phase + (k + r.uniform(-.25, .25)) / n * TAU
            pit = pitch[0] + (pitch[1] - pitch[0]) * tt + r.normal(0, .09)
            d = np.array([np.cos(a) * np.cos(pit), np.sin(a) * np.cos(pit), np.sin(pit)])
            br = min(rad * .42, .012 + .013 * L)
            l = bend_limb(r, q, d, L, br, br * .22, 7, sag * (1 - tt * .6), lift, limb_wob)
            T.limbs.append(l)
            dress(T, l, L, sprays, size, smax, hang, spray_ang, roll, soft, far_len, far_w, tt, vertical, fat)
        phase += 2.4
        z += gap * (1 - .58 * t) * r.uniform(.85, 1.15)
    p, d, _ = tr.at(1)                                       # leader
    ln = (.040 * H) ** .8 + .30
    for k in range(3):                                       # slim spire, one spray per side
        a = k / 3 * TAU
        o = np.array([np.cos(a), np.sin(a), 0])
        T.spray(tr.at(.972 - .012 * k)[0], d + o * .10, np.cross(d, o), ln, "A", 2, 0, .1, ln * .34, soft)
    for k in range(2):
        a = k / 2 * np.pi
        T.far_spray(tr.at(.94)[0], d, [np.cos(a), np.sin(a), 0], (.07 * H) ** .85 + .3, "A", 1, 0, width=((.07 * H) ** .85 + .3) * .42)
    for _ in range(stubs):                                   # dead lower branches
        zz = crown0 * r.uniform(.18, 1.15) + .3
        q, _, rad = on(zz); a = r.uniform(0, TAU); pit = r.uniform(-.35, .2)
        L = r.uniform(.25, 1) ** 1.5 * (.7 + spread * .28)
        T.limbs.append(bend_limb(r, q, [np.cos(a), np.sin(a), np.sin(pit)], L, min(.035, rad * .3), .004, 5, .15, 0, .10, 2))
    return T


def dress(T, l, L, sprays, size, smax, hang, ang, roll, soft, far_len, far_w, tt, vertical, fat):
    """Side sprays along a branch, a spray at its tip, and the one or two big cards that replace them in LOD1."""
    r = T.r
    n = max(4, int(round(sprays * min(1.25, .46 + L / 5.2))))
    for i in range(n):
        u = .07 + .89 * (i + r.uniform(.1, .9)) / n
        p, d, _ = l.at(u)
        up = unit(UP - d * d[2]); side = 1 if i % 2 else -1
        ln = np.clip(size * L * (1.10 - .55 * u) * r.uniform(.8, 1.2) + .22, .35, smax)
        dd = side_dir(d, up, side, np.radians(ang) * r.uniform(.75, 1.15))
        dd = unit(dd + UP * r.normal(-.06 - vertical * .35, .13))
        s = np.cross(dd, up); q = side * vertical * r.uniform(.6, 1.2) + r.normal(0, roll)
        T.spray(p, dd, unit(up * np.cos(q) + unit(s) * np.sin(q)), ln, "A" if ln > .85 else r.choice(["B", "C"]), 2 if ln > .6 else 1, hang * r.uniform(.6, 1.6), soft=soft,
                width=ln * (.66 if ln > .85 else 1.08) * fat)
    p, d, _ = l.at(.80 if L > 1 else .55)
    ln = np.clip(L * .36 + .25, .4, smax)
    T.spray(p, d, unit(UP - d * d[2] + r.normal(0, .15, 3)), ln, "A", 2, hang, soft=soft, width=ln * .60 * fat)
    a, _, _ = l.at(.10); b, d, _ = l.at(1.0)
    w = np.clip(L * .62 * far_w, .5, smax * 2.4)
    v = b - a; ln = np.linalg.norm(v) * 1.10 * far_len
    side = unit(np.cross(v, UP))
    q = r.normal(0, .35)
    T.far_spray(a, v + UP * .06 * ln, unit(np.cross(side, v) * np.cos(q) + side * np.sin(q) * np.linalg.norm(v)), ln, "A", 2 if tt < .6 else 1, .10 + hang * .4, .32 + vertical * .5, max(w, .75))
    if tt < .93:                                             # a second, steeper card fills the gap below the branch
        q = r.choice([-1, 1]) * (.75 + vertical * .3)
        m, _, _ = l.at(.12 + .1 * r.random())
        T.far_spray(m, v - UP * (.10 + vertical * .12) * ln, unit(np.cross(side, v) * np.cos(q) + side * np.sin(q) * np.linalg.norm(v)), ln * .92, "A", 1, .05, .1, max(w * .85, .65))


# --- irregular crowns: shore pine, maple, hickory -----------------------------------------------------------------

def spread_dirs(r, d, n, ang, jitter=.18, flat=0.0):
    """n directions around d at ang radians from it."""
    a = unit(np.cross(d, UP if abs(d[2]) < .95 else [1, 0, 0])); b = np.cross(d, a)
    ph = r.uniform(0, TAU)
    out = []
    for k in range(n):
        th = ph + k * 2.4 + r.normal(0, .25)
        g = ang * r.uniform(1 - jitter, 1 + jitter)
        v = d * np.cos(g) + (a * np.cos(th) + b * np.sin(th)) * np.sin(g)
        v[2] *= 1 - flat
        out.append(unit(v))
    return out


def broad(seed, H, R, crown0, spread, stems=1, limbs=14, kids=6, twigs=4, ang=(.95, .45), kid_ang=.75, lift=.3, sag=0.0, tile=1.2, leaf=(.75, 1.15),
          leaf_ang=.8, droop=.18, lean=(0, 0), wob=.02, flare=(.4, .5, 5), power=.75, shape="oval", wraps=2, limb_wob=.09, sides=12, segs=14,
          centre=.62, squash=.8, stubs=4, stem_spread=.35, flat=0.0, kink=0, far=2, far_size=1.9, lod1_limbs=8, soft=.6, tuft=False, thick=.55, width=1.0):
    """Trunk(s) > limbs > side branches > leaf sprays."""
    T = Tree(seed, tile, flare); r = T.r
    T.trunk_sides, T.trunk_segs, T.wraps, T.squash, T.lod1_limbs = sides, segs, wraps, squash, lod1_limbs
    T.limb_sides, T.limb_segs = {1: 6, 2: 4, 3: 3}, {1: 5, 2: 3, 3: 2}
    ph = r.uniform(0, TAU)
    for i in range(stems):
        if stems == 1:
            T.trunks.append(trunk(r, H * .97, R, lean, wob, .025, power=power, kink=kink))
        else:
            a = ph + i / stems * TAU + r.normal(0, .2)
            q = stem_spread * r.uniform(.6, 1.15)
            tr = trunk(r, H * r.uniform(.78, .97), R * r.uniform(.75, 1.05), (np.cos(a) * q, np.sin(a) * q), wob, .02, power=power)
            tr.p[:, :2] += np.array([np.cos(a), np.sin(a)]) * R * .75
            T.trunks.append(Limb(tr.p, tr.r))
    ax = np.mean([t.at(.7)[0] for t in T.trunks], 0)
    T.centre = np.array([ax[0], ax[1], H * centre])
    per = max(1, limbs // stems)
    for tr in T.trunks:
        for i in range(per):
            t = (i + r.uniform(.15, .85)) / per
            z = crown0 + (H * .94 - crown0) * t
            u = np.interp(z, tr.p[:, 2], tr.s) / tr.length
            if u >= .99:
                continue
            p, d, rad = tr.at(u)
            env = dict(oval=np.sin(np.pi * np.clip(.16 + .80 * t, 0, 1)) ** .7, dome=(1 - t ** 2.2) ** .6 * .9 + .12, flag=.45 + .55 * t)[shape]
            L = spread * env * r.uniform(.78, 1.12)
            g = ang[0] + (ang[1] - ang[0]) * t
            a = ph + i * 2.4 + r.normal(0, .3)
            o = np.array([np.cos(a), np.sin(a), 0])
            if stems > 1:                                    # keep the limbs of each stem on its own side
                o = unit(o + unit((tr.at(.8)[0] - ax) * [1, 1, 0]) * .8)
            br = min(rad * thick, .02 + .016 * L)
            l = bend_limb(r, p, o * np.sin(g) + UP * np.cos(g), L, br, br * .3, 8, sag, lift, limb_wob)
            T.limbs.append(l)
            clothe(T, l, L, kids, twigs, kid_ang, leaf, leaf_ang, droop, limb_wob, flat, soft, tuft, far, far_size, width)
        p, d, _ = tr.at(.90)
        l = Limb([p, tr.at(.95)[0], tr.at(1)[0]], [tr.at(.9)[2], tr.at(.95)[2], tr.r[-1]], 2)
        clothe(T, l, spread * .35, 4, twigs, kid_ang, leaf, leaf_ang, droop, limb_wob, flat, soft, tuft, far, far_size, width, first=.1)
    for _ in range(stubs):
        tr = T.trunks[r.integers(stems)]
        p, d, rad = tr.at(np.interp(crown0 * r.uniform(.4, 1.1), tr.p[:, 2], tr.s) / tr.length)
        a = r.uniform(0, TAU)
        T.limbs.append(bend_limb(r, p, [np.cos(a), np.sin(a), r.uniform(-.1, .5)], r.uniform(.3, 1.3) * spread * .3, min(.03, rad * .4), .004, 5, .1, .1, .12, 2))
    return T


def clothe(T, l, L, kids, twigs, kid_ang, leaf, leaf_ang, droop, wob, flat, soft, tuft, far, far_size, width, first=.28):
    r = T.r
    tips = []
    for i in range(kids):
        u = first + (1 - first) * (i + r.uniform(.2, .9)) / kids
        p, d, rad = l.at(u)
        K = max(L * .52 * (1.15 - .6 * u) * r.uniform(.8, 1.2), .3)
        k = bend_limb(r, p, spread_dirs(r, d, 1, kid_ang, flat=flat)[0], K, rad * .6, .006, 5, 0, .22, wob, 2)
        T.limbs.append(k); tips.append((k, K))
    tips.append((l, L * .5))
    for k, K in tips:
        for j in range(twigs):
            u = (.97 - .12 * j) if tuft else .30 + .68 * (j + r.uniform(.1, .9)) / twigs
            p, d, _ = k.at(max(u, .2))
            o = unit(p - T.centre)
            dd = unit(spread_dirs(r, d, 1, leaf_ang * (.35 if j == 0 and tuft else 1), flat=flat)[0] + o * .28 + UP * .10)
            up = unit(UP * .8 + o * .5 + r.normal(0, .35, 3))
            up = unit(up - dd * (up @ dd))
            ln = r.uniform(*leaf)
            c = r.choice(["A", "B", "C"], p=[.4, .3, .3])
            T.spray(p, dd, up, ln, c, 2, droop * r.uniform(.5, 1.5), .22, ln * (.52 if c == "A" else .85) * width, soft)
    pts = [k.at(.55) for k, _ in tips]
    order = r.permutation(len(pts))[:far]
    for j in order:                                          # LOD1: a few big sprays per limb
        p, d, _ = pts[j]
        o = unit(p - T.centre)
        up = unit(UP * .6 + o * .6 + r.normal(0, .5, 3)); dd = unit(d + o * .4)
        ln = np.mean(leaf) * far_size * r.uniform(.85, 1.2)
        T.far_spray(p - dd * ln * .40, dd, unit(up - dd * (up @ dd)), ln, r.choice(["A", "B", "C"]), 1, .1, .3, ln * .85 * width)


# --- the set ------------------------------------------------------------------------------------------------------

def spruce(seed, H, R, **k):
    return conifer(seed, H, R, **{**dict(tile=1.5, pitch=(-.18, .55), sag=.30, lift=.42, hang=.20, spray_ang=50, vertical=.30, wraps=2), **k})


def hemlock(seed, H, R, **k):
    return conifer(seed, H, R, **{**dict(tile=1.4, pitch=(.02, .40), sag=.42, lift=-.10, hang=.26, spray_ang=48, top_droop=1.0, vary=.26, limb_wob=.06, vertical=.12), **k})


def cedar(seed, H, R, **k):
    return conifer(seed, H, R, **{**dict(tile=1.8, pitch=(-.12, .42), sag=.60, lift=.70, hang=.34, spray_ang=46, vertical=.55, flare=(1.0, 1.3, 6), top_droop=.5, power=1.0), **k})


TREES = {
    # name: (species, builder, what it is)
    "spruce_sitka_a": ("sitka_spruce", lambda: spruce(101, 34, .62, crown0=6.0, spread=5.6, gap=1.22, per=5, sprays=9, stubs=16, sides=16, segs=20, flare=(.75, 1.0, 5)), "Mature Sitka spruce, buttressed trunk, clear lower stem with dead snags"),
    "spruce_sitka_b": ("sitka_spruce", lambda: spruce(102, 23, .36, crown0=1.9, spread=4.4, gap=.92, per=5, sprays=9, stubs=9), "Sitka spruce, dense and conical, branches almost to the ground"),
    "spruce_sitka_c": ("sitka_spruce", lambda: spruce(103, 9, .13, crown0=.45, spread=2.3, gap=.50, per=5, sprays=9, stubs=0, tile=1.0, wraps=1, sides=10, segs=12, flare=(.35, .3, 5)), "Young Sitka spruce, full to the ground, good cover"),
    "hemlock_western_a": ("western_hemlock", lambda: hemlock(111, 28, .46, crown0=5.0, spread=4.9, gap=1.05, per=5, sprays=10, stubs=16), "Mature western hemlock with a nodding top"),
    "hemlock_western_b": ("western_hemlock", lambda: hemlock(112, 15, .21, crown0=1.2, spread=3.4, gap=.72, per=5, sprays=9, stubs=5, top_droop=.8, wraps=1, sides=12, segs=14), "Younger western hemlock, soft drooping branches"),
    "pine_shore_a": ("shore_pine", lambda: broad(121, 13, .21, 4.2, 3.0, limbs=20, kids=6, twigs=5, ang=(1.45, .55), kid_ang=.85, lift=.55, sag=.10, tile=1.1, leaf=(.90, 1.35), width=1.3, leaf_ang=.75, droop=.04, wob=.022, power=.8, shape="dome", squash=.9, tuft=True, stubs=9, far=6, far_size=1.75, wraps=1), "Tall shore pine, open crown of tufts"),
    "pine_shore_b": ("shore_pine", lambda: broad(122, 6.2, .17, 1.3, 2.5, limbs=17, kids=6, twigs=5, ang=(1.45, .7), kid_ang=.9, lift=.55, tile=1.0, leaf=(.75, 1.10), width=1.3, leaf_ang=.8, droop=.02, wob=.03, kink=.055, power=.7, shape="dome", squash=.8, tuft=True, stubs=5, limb_wob=.17, far=6, far_size=1.75, wraps=1), "Stunted, twisted shore pine of bogs and headlands"),
    "pine_shore_c": ("shore_pine", lambda: broad(123, 8.5, .20, 2.6, 3.0, limbs=18, kids=6, twigs=5, ang=(1.4, .7), kid_ang=.85, lift=.35, tile=1.0, leaf=(.80, 1.20), width=1.3, leaf_ang=.75, droop=.03, wob=.02, lean=(.42, .06), kink=.02, power=.7, shape="flag", squash=.7, tuft=True, stubs=7, limb_wob=.13, far=6, far_size=1.75, wraps=1), "Wind-swept shore pine leaning to +X, for the coast"),
    "redcedar_western_a": ("western_redcedar", lambda: cedar(131, 29, .85, crown0=4.2, spread=5.0, gap=1.02, per=5, sprays=9, stubs=12, sides=20, segs=20), "Old western redcedar with a wide fluted base"),
    "redcedar_western_b": ("western_redcedar", lambda: cedar(132, 16, .36, crown0=.9, spread=3.7, gap=.74, per=5, sprays=9, stubs=3, flare=(.7, .7, 5)), "Younger western redcedar, sweeping branches to the ground"),
    "cedar_yellow_a": ("yellow_cedar", lambda: cedar(141, 21, .40, crown0=2.8, spread=3.3, gap=.80, per=5, sprays=8, stubs=9, hang=.50, vertical=.85, pitch=(-.25, .25), top_droop=1.1, flare=(.6, .8, 5), vary=.28), "Alaska yellow-cedar, narrow with limp hanging sprays"),
    "maple_douglas_a": ("douglas_maple", lambda: broad(151, 8.5, .105, 2.0, 2.5, stems=4, limbs=32, kids=6, twigs=4, ang=(.95, .4), kid_ang=.75, lift=.25, tile=1.0, leaf=(.80, 1.20), width=1.15, droop=.20, wob=.03, flare=(.3, .25, 4), power=.7, wraps=1, sides=9, segs=10, squash=.9, centre=.6, stem_spread=.30, far=6, far_size=1.7, lod1_limbs=8), "Douglas maple, multi-stemmed understorey tree"),
    "maple_douglas_b": ("douglas_maple", lambda: broad(152, 5.2, .07, 1.0, 1.8, stems=3, limbs=24, kids=5, twigs=4, ang=(1.0, .45), kid_ang=.8, lift=.25, tile=.9, leaf=(.65, 1.0), width=1.15, droop=.20, wob=.035, flare=(.3, .2, 4), power=.7, wraps=1, sides=8, segs=9, squash=.9, centre=.58, stem_spread=.34, far=6, far_size=1.7, lod1_limbs=6), "Small Douglas maple, shrubby, for clearings and stream banks"),
    "hickory_shagbark_a": ("shagbark_hickory", lambda: broad(161, 21, .36, 5.6, 5.4, limbs=26, kids=8, twigs=6, ang=(1.35, .40), kid_ang=.75, lift=.30, sag=.12, tile=1.6, leaf=(1.25, 1.90), width=1.15, droop=.22, wob=.014, flare=(.45, .6, 5), power=.8, wraps=2, sides=14, segs=16, squash=1.0, centre=.58, far=9, far_size=1.7, lod1_limbs=14, stubs=5), "Shagbark hickory, straight trunk with peeling plates, tall oval crown"),
}

if __name__ == "__main__":
    for name, (sp, fn, _) in TREES.items():
        T = fn()
        print(f"{name:22s} LOD0 {T.build(0)[1]:6d}  LOD1 {T.build(1)[1]:5d}  limbs {len(T.limbs)} sprays {len(T.sprays)}")
