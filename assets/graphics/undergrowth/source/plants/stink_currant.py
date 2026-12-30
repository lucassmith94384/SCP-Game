"""Stink currant, Ribes bracteosum. Erect, thornless, 1.5-3 m, by streams and in wet thickets. Thin leaves 5-20 cm across, cut deeply into 5-7 sharp,
toothed lobes, on stalks as long as the blade. Upright strings of 20-40 small whitish flowers, 15-30 cm long, then blue-black berries with a chalky bloom."""
from plantlib import *
CELLS = dict(L1=(0, .5, .5, .5), L2=(.5, .5, .5, .5), L3=(.5, 0, .5, .5), RB=(0, 0, .16, .5), RF=(.17, 0, .16, .5))
ATTACH, SIZE = .33, 2048
SHADER = dict(underside="Color(1.10, 1.12, 1.06, 1)", translucency=.38)
GREEN, STALK = (.048, .128, .030), (.150, .190, .060)


def sheet():
    s = Sheet(401, .62); r = s.r
    for i, name in enumerate(("L1", "L2", "L3")):
        x, y, w, h = CELLS[name]
        ang, size = ([0, 42, -42, 86, -86, 130, -130], [1, .94, .94, .80, .80, .52, .52]) if i != 1 else ([0, 50, -50, 104, -104], [1, .92, .92, .66, .66])
        v, f, c = palmate_leaf(r, np.array(GREEN) * (1, 1.14, .88)[i], ang, size, 25 if i != 1 else 31, .44, teeth=11, tooth=.046, double=.7, side=8, vein=1.5, quilt=.022, tip=1.06, base=.07, droop=.10, rings=44, n=620)
        sprays.place(s, v, f, c, np.array([x + w / 2, y + h * ATTACH, .02]), r.normal(0, .04), 0, 0, .285)
    for name in ("RB", "RF"):
        cell = CELLS[name]; x, y, w, h = cell
        main, ma, L = main_twig(s, cell, .95, .03, .0026, .0010, STALK)
        n = 34
        for i in range(n):
            u = .16 + .82 * (i + r.uniform(-.45, .45)) / n
            if name == "RB" and r.random() < .18:            # some never set fruit
                continue
            q, a = sprays.at(main, ma, u); sd = 1 if i % 2 else -1
            st, _ = sprays.path(r, q, a + sd * r.uniform(.7, 1.3), .030 * (1.15 - .6 * u) * r.uniform(.8, 1.2), sd * .4, 5, .03, r.uniform(-.8, .9))
            s.tube(st, .0010, .0009, STALK, 4)
            v, f, c = simple_leaf(r, np.array(STALK), lambda t: .13 * np.sin(np.pi * t) ** .7, veins=2, na=7, nb=5)   # little bract at each joint
            sprays.place(s, v, f, c, q, a + sd * .5, .2, 0, .020)
            e = st[-1] + [0, 0, .012]
            if name == "RB":
                ripe = np.interp(u, [0, .75, 1], [1, .8, .1])
                col = np.array([.080, .105, .190]) * ripe + np.array([.20, .06, .07]) * (1 - ripe)
                s.rough = .55
                ball(s, e, .0108 * np.interp(u, [0, 1], [1.08, .62]) * r.uniform(.9, 1.1), col * r.uniform(.8, 1.25), 1.05, (sd * .8, .1, .5), .14, shine=.62)
                s.rough = .62
            else:
                for k in range(5):
                    v, f, c = simple_leaf(r, np.array([.56, .52, .40]) * r.uniform(.9, 1.1), lambda t: .26 * np.sin(np.pi * np.clip(t, 0, 1) ** .8) ** .8, veins=2, vein=.9, mid=.8, bend=-.2, na=9, nb=5)
                    sprays.place(s, v, f, c, e, k / 5 * TAU + r.uniform(0, .5), .2, 0, .0125)
                ball(s, e + [0, 0, .003], .0034, (.30, .11, .07), n=6)
    return s


def stem():
    return twig_bark(410, (74, 58, 40), (118, 96, 70), (156, 136, 106), 22, 3, pits=14, pit_col=(150, 128, 78), relief=3, rough=.76, rings=3)


def plant(seed, H, R, stems, leaves, blade):
    P = Plant(seed, CELLS, H, R, soft=.38, tile=.14); r = P.r
    for i, l in enumerate(canes(P, stems, .0115, (.10, .55), leaves, blade, ("L1", "L2", "L3"), ATTACH, stalk=.95, first=.30, base=.16, wob=.09, droop=.24, cup=.06, tilt=(.30, -.05, -.32), stalk_pitch=(1.1, .65, .20),
                                stalk_r=.0021, length=(.68, 1.0))):
        for k in range(2 + i % 2):                                   # strings of fruit rise from the upper joints
            q, d, _ = l.at(1 - .13 * k)
            u = unit(d * .5 + azimuth(r.uniform(0, TAU)) * r.uniform(.2, .7) + UP * .9)
            h = r.uniform(.19, .27)
            s0 = unit(np.cross(u, [.3, 1, .1]))
            for g in (0, np.pi / 2):                         # two crossed, slightly nodding strips
                P.card(q, u, s0 * np.cos(g) + np.cross(u, s0) * np.sin(g), h, "RF" if (i + k) % 6 == 0 else "RB", 1, 3, droop=.10 if g else -.05, soft=.5)
    return P


VARIANTS = {"currant_stink_a": (lambda: plant(401, 2.1, 1.1, 8, 11, .235), "Tall streamside bush with strings of blue berries"),
            "currant_stink_b": (lambda: plant(402, 1.2, .70, 5, 8, .19), "Younger, half height")}
