"""Spreading wood fern, Dryopteris expansa. Loose crown of soft, lacy, light green fronds, 0.4-0.9 m, on bare scaly stalks a third of their length. Blade broadly
triangular and three times divided. On the lowest pair of leaflets the first lower segment is far longer than its upper partner. Dies back in winter."""
from plantlib import *
SIZE = 1024
CELLS = dict(F1=(0, 0, .5, 1), F2=(.5, 0, .5, 1), CR=(.03, .0, .15, .27))
SHADER = dict(underside="Color(1.10, 1.12, 1.04, 1)", translucency=.38)
GREEN, RIB, SCALE = (.052, .122, .032), (.150, .185, .070), (.150, .080, .038)


def segment(r, col, lobes):
    """Smallest unit: a leaflet cut into toothed lobes."""
    return simple_leaf(r, col, lambda t: (.215 * (1 - t) ** .62 * np.minimum(1, t / .05 + .25)) * (1 - .62 * np.abs(np.cos(t * lobes * np.pi)) ** 1.6) + .010, veins=lobes, slope=.5, vein=1.15, mid=1.35,
                       quilt=.004, fold=.10, bend=r.uniform(-.18, .02), teeth=lobes * 3, tooth=.10, na=57, nb=7)


def pinnule(s, q, a, ln, col, z):
    """Second division: cut to the rib when it is long enough, otherwise just lobed."""
    r = s.r
    if ln < .040:
        v, f, c = segment(r, col, 6)
        sprays.place(s, v, f, c, q + [0, 0, z], a, r.normal(-.04, .08), r.normal(0, .15), ln)
        return
    p, pa = sprays.path(r, q, a, ln, r.normal(0, .08), 9, .02)
    s.tube(p, .0010, .0005, RIB, 4)
    n = max(5, int(ln / .0105))
    for i in range(n):
        u = (i + .6) / n
        for sd in (-1, 1):
            b, ba = sprays.at(p, pa, u)
            v, f, c = segment(r, col * r.uniform(.94, 1.06), 4)
            sprays.place(s, v, f, c, b + [0, 0, z + .001 * i % .004], ba + sd * np.interp(u, [0, 1], [1.12, .55]), r.normal(-.03, .06), 0, ln * .30 * (1 - u) ** .62 + .006)


def one(s, cell, green):
    r = s.r; x, y, w, h = cell
    main, ma, L = main_twig(s, cell, .975, .022, .0050, .0012, RIB, 40)
    n = 15
    us = .315 + .665 * (np.arange(n) / (n - 1)) ** .80       # leaflet pairs stand wide apart below and close up toward the tip
    for i, u in enumerate(us):
        t = i / (n - 1)
        gap = us[min(i + 1, n - 1)] - us[min(i, n - 2)] if i < n - 1 else us[-1] - us[-2]
        half = (w * .480) * (1 - t) ** .90 * np.interp(t, [0, .1, .3], [.92, 1.0, .97]) + .012
        for sd in (-1, 1):
            q, a = sprays.at(main, ma, u + sd * .005)
            col = np.array(green) * r.uniform(.86, 1.16) * (1 + .25 * t)
            lie = a + sd * np.interp(t, [0, 1], [1.33, .70])
            if half < .035:                                  # near the tip a leaflet is one lobed blade
                v, f, c = segment(r, col, 6); sprays.place(s, v, f, c, q, lie, 0, 0, half)
                continue
            p, pa = sprays.path(r, q, lie, half, -sd * .22, 16, .015, .06)
            s.tube(p, .0019 * (1 - .6 * t), .0006, RIB, 4)
            m = max(4, int(half / .0165))
            for k in range(m):
                v = (k + .7) / m
                for low in (-1, 1):                          # low = 1: the side that faces the frond's foot
                    ln = gap * .67 * (1 - v) ** .55 * min(1, half / .06) + .004
                    if i == 0:                               # the long spurs of the lowest pair
                        ln *= np.interp(v, [0, .5, 1], [2.3, 1.3, 1]) if low == 1 else np.interp(v, [0, .5, 1], [.80, .95, 1])
                    elif i == 1 and low == 1:
                        ln *= 1.08
                    b, ba = sprays.at(p, pa, v)
                    pinnule(s, b, ba + sd * low * np.interp(v, [0, 1], [1.30, .60]), ln, col * r.uniform(.93, 1.07), .002 + .003 * (i % 2))
    scales(s, main, ma, 170, .016, .0050, SCALE, (.30, .17, .08), .9, (0, .16))
    scales(s, main, ma, 60, .010, .0032, SCALE, (.30, .17, .08), .8, (.12, .34))


def sheet():
    s = Sheet(461, .70)
    one(s, CELLS["F1"], GREEN); one(s, CELLS["F2"], np.array(GREEN) * (1.18, 1.08, 1.0))
    fiddlehead(s, CELLS["CR"], (.120, .165, .060), SCALE, 1.5)
    return s


def stem():
    return twig_bark(470, (52, 34, 18), (104, 84, 46), (150, 136, 80), 26, 6, peel=.25, peel_col=(112, 72, 40), relief=4, rough=.88)


def plant(seed, fronds, length):
    P = Plant(seed, CELLS, length * .72, length * .80, soft=.32, tile=.08); r = P.r
    P.limb(Limb([[0, 0, -.05], [0, 0, .02], [0, 0, .05]], [length * .06, length * .055, length * .02]), 7, 2)
    ph = r.uniform(0, TAU)
    for i in range(fronds):
        t = (i + .5) / fronds
        a = ph + i * 2.39996 + r.normal(0, .15)
        frond(P, azimuth(a) * length * (.012 + .045 * t) + UP * .02, a, np.interp(t, [0, 1], [1.30, .82]) + r.normal(0, .07), length * np.interp(t, [0, .4, 1], [.72, 1.02, .95]) * r.uniform(.88, 1.10), "F1" if i % 2 else "F2",
              arch=np.interp(t, [0, 1], [.85, 1.10]) * r.uniform(.85, 1.2), late=1.35, nu=6, nv=8, fold=.10, hang=.16, sway=r.normal(0, .16), twist=r.normal(0, .28), stipe=.31, r0=.0034)
    for i in range(3):
        a = r.uniform(0, TAU)
        standing(P, azimuth(a) * length * .03 + UP * .01, UP + azimuth(a) * .2, length * r.uniform(.20, .34), "CR", 2)
    return P


VARIANTS = {"fern_wood_a": (lambda: plant(461, 21, .95), "Full crown of lacy fronds"),
            "fern_wood_b": (lambda: plant(462, 11, .62), "Small, low")}
