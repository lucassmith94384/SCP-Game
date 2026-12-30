"""Thimbleberry, Rubus parviflorus. Thicket of spindly, thornless canes, 0.5-2 m, tan and papery. Leaves 10-20 cm across, soft, light green
and wrinkled, 5 pointed lobes like a maple. White flowers 3-5 cm with petals like crumpled tissue, then flat red berries, both at the cane tips."""
from plantlib import *
CELLS = dict(L1=(0, .5, .5, .5), L2=(.5, .5, .5, .5), L3=(.5, 0, .5, .5), FL=(0, .25, .25, .25), FR=(.25, .25, .25, .25), BD=(0, 0, .25, .25))
ATTACH = .31
SIZE = 2048
SHADER = dict(underside="Color(1.12, 1.14, 1.12, 1)", translucency=.40)
GREEN = (.082, .150, .032)


def petal(r):
    v, f, c = simple_leaf(r, np.array([.74, .74, .70]) * r.uniform(.94, 1.04), lambda t: .40 * np.sin(np.pi * np.clip(t, 0, 1) ** .72) ** .60, veins=5, slope=.3, vein=.97, mid=.96, quilt=.03, fold=.12, bend=.12, mottled=.0)
    v[:, 2] += .035 * np.sin(v[:, 0] * 31 + r.uniform(0, 6)) * np.sin(v[:, 1] * 23 + r.uniform(0, 6))
    return v, f, c


def sepals(s, p, size, r, col=(.10, .15, .045), n=5):
    for i in range(n):
        v, f, c = simple_leaf(r, col, lambda t: .17 * (1 - t) ** .8 + .004, veins=4, vein=1.1, mid=1.2, fold=.2, bend=-.1)
        sprays.place(s, v, f, c, p, i / n * TAU + .6, 0, 0, size)


def sheet():
    s = Sheet(361); r = s.r
    for i, name in enumerate(("L1", "L2", "L3")):
        x, y, w, h = CELLS[name]
        ang, size = ([0, 50, -50, 104, -104], [1, .86, .86, .60, .60]) if i != 1 else ([0, 46, -46, 98, -98, 140, -140], [1, .90, .90, .70, .70, .50, .50])
        v, f, c = palmate_leaf(r, np.array(GREEN) * (1, 1.12, .88)[i], ang, size, 36 if i != 1 else 31, .60, teeth=10, tooth=.032, double=.8, side=7, vein=1.45, quilt=.042, tip=1.0, base=.07, droop=.08, rings=44, n=560)
        sprays.place(s, v, f, c, np.array([x + w / 2, y + h * ATTACH, .02]), r.normal(0, .04), 0, 0, .315)
    x, y, w, h = CELLS["FL"]; p = np.array([x + w / 2, y + h / 2, .02])
    sepals(s, p - [0, 0, .015], .112, r)
    for i in range(5):
        sprays.place(s, *petal(r), p + [0, 0, .003 * i], i / 5 * TAU + r.normal(0, .05), .10, 0, .112)
    for i in range(90):
        a, q = r.uniform(0, TAU), .030 * r.random() ** .5
        ball(s, p + [np.cos(a) * q, np.sin(a) * q, .035 - q * .3], .0034, np.array([.52, .40, .12]) if q > .014 else np.array([.40, .42, .14]), n=5)
    x, y, w, h = CELLS["FR"]; p = np.array([x + w / 2, y + h / 2, .02])
    sepals(s, p - [0, 0, .01], .115, r)
    for i in range(150):                                     # a shallow dome of drupelets
        q = .066 * np.sqrt((i + .5) / 150); a = i * 2.39996
        ball(s, p + [np.cos(a) * q, np.sin(a) * q, .045 * np.sqrt(max(1 - (q / .07) ** 2, 0))], .0078, np.array([.46, .020, .022]) * r.uniform(.8, 1.2), gloss=.6, n=8)
    x, y, w, h = CELLS["BD"]; p = np.array([x + w / 2, y + h * .5, .02])     # unripe berry and pointed sepals
    sepals(s, p, .112, r, (.115, .165, .055))
    for i in range(60):
        q = .036 * np.sqrt((i + .5) / 60); a = i * 2.39996
        ball(s, p + [np.cos(a) * q, np.sin(a) * q, .03], .0062, np.array([.34, .30, .13]) * r.uniform(.85, 1.15), gloss=.3, n=6)
    return s


def stem():
    return twig_bark(370, (84, 60, 38), (134, 104, 72), (170, 144, 108), 24, 4, peel=.45, peel_col=(160, 136, 104), relief=4, rough=.8)


def plant(seed, H, R, stems, leaves, blade):
    P = Plant(seed, CELLS, H, R, soft=.40, tile=.10); r = P.r
    for i, l in enumerate(canes(P, stems, .0055, (.05, .50), leaves, blade, ("L1", "L2", "L3"), ATTACH, stalk=.70, first=.34, base=.30, droop=.22, cup=.10, tilt=(.35, .02, -.30))):
        if i % 4 == 3:
            continue
        q, d, _ = l.at(1)                                    # loose cluster at the cane tip
        for k in range(4):
            b = k / 4 * TAU + r.uniform(0, 1)
            pd = P.limb(bend_limb(r, q, unit(d + azimuth(b) * .8 + UP * .5), r.uniform(.06, .11), .0014, .0011, 4, 0, .1, .05, 2), 3, 1)
            e, ed, _ = pd.at(1); fl = ("FL", "FL", "FR", "BD")[(k + i) % 4]
            face = unit(ed + UP * .5 + r.normal(0, .2, 3)); dd = unit(np.cross(face, [.3, .9, .2]))
            z = .055 if fl == "FL" else .034
            P.card(e + face * .004, dd, face, z, fl, 2, 2, .5, cup=-.25 if fl == "FL" else .45, soft=.1)
    return P


VARIANTS = {"thimbleberry_a": (lambda: plant(361, 1.35, .80, 11, 9, .205), "Thicket in flower and fruit"),
            "thimbleberry_b": (lambda: plant(362, .75, .55, 8, 7, .160), "Low patch")}
