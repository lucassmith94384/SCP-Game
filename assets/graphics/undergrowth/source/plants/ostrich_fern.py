"""Ostrich fern, Matteuccia struthiopteris. A tall, regular vase of bright green plumes, 0.9-1.5 m, on a short dark stump. Fronds widest well above the middle, tapering
gradually to tiny leaflets near the ground and abruptly at the tip; 30-50 pairs of leaflets cut into 20-30 pairs of blunt lobes. In the centre stand a few stiff
spore fronds, a third as tall, dark brown, their leaflets rolled into beaded pods that last through the winter."""
from plantlib import *
SIZE = 2048
CELLS = dict(F1=(0, 0, .33, 1), F2=(.335, 0, .33, 1), SP=(.68, 0, .17, .60))
SHADER = dict(underside="Color(1.12, 1.14, 1.04, 1)", translucency=.40)
GREEN, RIB = (.062, .142, .030), (.185, .220, .080)


def pinna(r, col, lobes):
    """Leaflet cut almost to its rib into blunt lobes, drawn out to a fine point."""
    return simple_leaf(r, col, lambda t: (.074 * (1 - t ** 1.9) ** .75 + .003) * (1 - .66 * np.clip(np.cos(t * lobes * TAU) * .5 + .5, 0, 1) ** 3.2), veins=lobes, slope=.55, vein=1.12, mid=1.55, quilt=.003,
                       fold=.14, bend=r.uniform(-.14, .02), na=lobes * 9 + 1, nb=7)


def plume(s, cell, green):
    r = s.r; x, y, w, h = cell
    main, ma, L = main_twig(s, cell, .972, .010, .0058, .0011, RIB, 50)
    n = 46
    for i in range(n):
        t = i / (n - 1); u = .055 + .935 * t ** .94
        half = w * .485 * np.interp(t, [0, .12, .30, .50, .66, .78, .88, .95, 1], [.09, .24, .56, .86, 1.0, .95, .72, .42, .10])
        for sd in (-1, 1):
            q, a = sprays.at(main, ma, u + sd * .003)
            col = np.array(green) * r.uniform(.88, 1.14) * (1 + .22 * t) * r.uniform(.97, 1.03, 3)
            v, f, c = pinna(r, col, int(np.clip(half / .0060, 6, 26)))
            v[:, 0] += -sd * .10 * v[:, 1] ** 2              # tips sweep toward the top of the plume
            sprays.place(s, v, f, c, q + [0, 0, .003 + .002 * (sd > 0)], a + sd * (np.interp(t, [0, .5, .8, 1], [1.75, 1.36, 1.02, .55]) + r.normal(0, .025)), r.normal(-.05, .07), r.normal(0, .14), half * r.uniform(.96, 1.03))


def spore_frond(s, cell):
    r = s.r; x, y, w, h = cell; brown = np.array([.070, .034, .016])
    main, ma, L = main_twig(s, cell, .96, .015, .0066, .0026, brown * 1.3, 30)
    s.rough = .62
    n = 34
    for i in range(n):
        t = i / (n - 1); u = .24 + .75 * t
        ln = w * .60 * np.interp(t, [0, .2, .7, 1], [.40, .85, 1.0, .35])
        for sd in (-1, 1):
            q, a = sprays.at(main, ma, u)
            p, pa = sprays.path(r, q, a + sd * r.uniform(.42, .60), ln, -sd * .35, 16, .03, r.uniform(-.1, .5))
            k = np.arange(16)                                # rolled pods, pinched at regular intervals like beads
            s.tube(p, .0052, .0036, brown * r.uniform(.7, 1.4), 7)
            for j in range(1, 15, 2):
                ball(s, p[j] + [0, 0, .001], .0062 * (1 - .25 * j / 15), brown * r.uniform(.8, 1.7), 1.15, gloss=.2, n=7, shine=.55)
    s.rough = .66


def sheet():
    s = Sheet(481, .66)
    plume(s, CELLS["F1"], GREEN); plume(s, CELLS["F2"], np.array(GREEN) * (1.16, 1.06, 1.05))
    spore_frond(s, CELLS["SP"])
    return s


def stem():
    return twig_bark(490, (26, 18, 13), (56, 40, 27), (96, 74, 48), 24, 9, peel=.35, peel_col=(104, 72, 42), relief=6, rough=.92)


def plant(seed, fronds, length, spore, nv):
    P = Plant(seed, CELLS, length * .95, length * .62, soft=.30, tile=.10); r = P.r
    P.limb(Limb([[0, 0, -.06], [0, 0, .04], [0, 0, .11]], [length * .075, length * .070, length * .035]), 9, 3)     # stump
    ph = r.uniform(0, TAU)
    for i in range(fronds):                                  # one even ring, leaning out like a shuttlecock
        a = ph + i * TAU / fronds + r.normal(0, .07)
        frond(P, azimuth(a) * length * .040 + UP * .06, a, r.uniform(1.12, 1.30), length * r.uniform(.88, 1.08), "F1" if i % 2 else "F2", arch=r.uniform(.70, 1.05), late=2.4, nu=4, nv=nv, fold=.18, hang=.10,
              sway=r.normal(0, .08), twist=r.normal(0, .14), stipe=.10, r0=.0055)
    for i in range(spore):
        a = r.uniform(0, TAU)
        frond(P, azimuth(a) * length * .018 + UP * .07, a, r.uniform(1.30, 1.48), length * r.uniform(.36, .46), "SP", arch=.18, late=2, nu=2, nv=4, fold=.35, hang=0, twist=r.uniform(0, 3), stipe=0, soft=.4)
    return P


VARIANTS = {"fern_ostrich_a": (lambda: plant(481, 17, 1.40, 5, 12), "Tall vase of plumes with spore fronds"),
            "fern_ostrich_b": (lambda: plant(482, 11, .85, 2, 11), "Younger vase, knee-high")}
