"""Devil's club, Oplopanax horridus. 1-3 m, few crooked, sprawling stems about 3 cm thick, hardly branched, tan and packed with
yellow spines 5-10 mm long. Leaves 20-35 cm across with 7-9 sharp, doubly toothed lobes, held flat in tiers near the stem ends on
long spiny stalks. Bright red berries in an upright cone of 10-20 cm."""
from plantlib import *
CELLS = dict(L1=(0, .5, .5, .5), L2=(.5, .5, .5, .5), L3=(.5, 0, .5, .5), F=(0, 0, .25, .5), S=(.25, 0, .10, .5))
ATTACH = .37
SIZE = 2048
SHADER = dict(underside="Color(1.12, 1.16, 1.12, 1)", translucency=.32)
GREEN = (.044, .112, .030)


def sheet():
    s = Sheet(341); r = s.r
    for i, name in enumerate(("L1", "L2", "L3")):
        x, y, w, h = CELLS[name]
        col = np.array(GREEN) * (1, 1.1, .9)[i]
        ang = [0, 36, -36, 74, -74, 114, -114, 150, -150] if i != 1 else [0, 42, -42, 86, -86, 130, -130]
        size = [1, .97, .97, .92, .92, .78, .78, .56, .56] if i != 1 else [1, .96, .96, .90, .90, .72, .72]
        v, f, c = palmate_leaf(r, col, ang, size, 25 if i != 1 else 28, .60, teeth=13, tooth=.040, double=.7, side=8, vein=1.75, quilt=.030, tip=1.05, base=.10, droop=.12, rings=44, n=620)
        sprays.place(s, v, f, c, np.array([x + w / 2, y + h * ATTACH, .02]), r.normal(0, .04), 0, 0, .248)
        for a in np.radians(ang):                            # spines stand on the main veins too
            t = np.linspace(.15, .8, 9); p = np.stack([x + w / 2 + np.sin(a) * t * .23, y + h * ATTACH + np.cos(a) * t * .23, np.full(9, .035)], -1)
            s.needles(p, sprays.dirs(np.full(9, a) + r.choice([-1, 1], 9) * 1.0, 0, np.full(9, .5)), np.full(9, .007), .0012, (.30, .27, .10), (.42, .36, .16))
    x, y, w, h = CELLS["F"]                                  # berry cone
    s.tube(np.stack([np.full(12, x + w / 2), np.linspace(y, y + h * .93, 12), np.zeros(12)], -1), .0050, .0016, (.13, .14, .05))
    for t in np.sort(r.random(230)):
        rad = .086 * (1 - t) ** .75 * (.35 + .65 * min(1, t / .10)) + .006
        a = r.uniform(0, TAU); q = np.array([x + w / 2 + rad * np.cos(a) * r.uniform(.7, 1), y + .09 + t * .375, rad * np.sin(a)])
        ball(s, q, .0125 * r.uniform(.85, 1.1), np.array([.50, .014, .010]) * r.uniform(.75, 1.2), .86, (0, 1, .3), .5, 10)
        s.tube(np.stack([[x + w / 2, q[1] - .012, 0], q]), .0014, .0011, (.14, .13, .05), 4)
    x, y, w, h = CELLS["S"]                                  # spines
    n = 520
    side = r.choice([-1, 1], n); p = np.stack([x + w / 2 + side * r.uniform(.0, .012, n), r.uniform(y + .004, y + h - .008, n), r.uniform(0, .01, n)], -1)
    ang = side * r.normal(1.42, .30, n)
    s.needles(p, sprays.dirs(ang, 0, r.normal(.1, .3, n)), r.uniform(.016, .035, n), .0024, (.38, .27, .10), (.62, .50, .24))
    return s


def stem():
    return twig_bark(350, (92, 66, 38), (146, 114, 70), (186, 156, 104), 16, 6, pits=22, pit_col=(96, 64, 32), relief=6, rough=.86)


def plant(seed, H, R, stems, leaves, blade):
    P = Plant(seed, CELLS, H, R, soft=.35, tile=.20)
    r = P.r; ph = r.uniform(0, TAU)
    for i in range(stems):
        a = ph + i * 2.4 + r.normal(0, .25)
        g = r.uniform(.40, .78) if i else .25                # the foot sprawls, the end rises
        L = H * r.uniform(.72, 1.0) * (1.12 if i else 1.0)
        l = P.limb(bend_limb(r, azimuth(a) * r.uniform(.03, .14) - UP * .06, azimuth(a) * np.sin(g) + UP * np.cos(g), L, .0165, .0110, 11, 0, .85 * g, .16), 6, 7)
        bristles(P, l, .062, "S", .24, 2)
        n = leaves - (i % 3 == 2)
        for k in range(n):                                   # spiral, crowded toward the end
            u = 1 - .52 * (k / n) ** 1.15
            q, d, rad = l.at(u)
            b = a + k * 2.40 + r.normal(0, .2)
            pit = np.interp(k / n, [0, .35, 1], [1.05, .60, .22]) + r.normal(0, .08)
            size = blade * np.interp(k / n, [0, .2, .5, 1], [.62, .88, 1.05, .95]) * r.uniform(.9, 1.1)
            pt = P.limb(bend_limb(r, q, azimuth(b, pit), size * np.interp(k / n, [0, 1], [.55, 1.0]), .0042, .0030, 5, .10, 0, .06, 2), 3, 2)
            bristles(P, pt, .022, "S", .20, 1, .1)
            e, pd, _ = pt.at(1)
            out = unit(azimuth(b) + UP * np.interp(k / n, [0, .4, 1], [.25, -.05, -.24]) + r.normal(0, .06, 3))
            P.card(e - out * .004, out, upper(out, r, .16), size * 1.12, ("L1", "L2", "L3")[(i + k) % 3], 4, 3, ATTACH, droop=.20 * r.uniform(.6, 1.4), cup=.10, fold=.05)
        if i % 2 == 0:
            q, d, _ = l.at(1)
            standing(P, q - d * .01, unit(d * .5 + UP * 1.5), blade * .66, "F")
    return P


VARIANTS = {"devils_club_a": (lambda: plant(341, 2.25, 1.25, 6, 11, .43), "Mature thicket with berry cones"),
            "devils_club_b": (lambda: plant(342, 1.20, .75, 4, 7, .30), "Young plant, chest-high leaves")}
