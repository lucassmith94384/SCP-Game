"""Labrador tea, Rhododendron groenlandicum. Evergreen bog shrub, 0.3-1 m, stiff upright twigs covered in rusty wool. Leaves 2-6 cm by
0.5-1.5 cm, leathery, dark green, wrinkled, edges rolled under, drooping, with thick rust-coloured wool below. White starry flowers, 10-35 in a
rounded head at the twig tips."""
from plantlib import *
S = .30
CELLS = dict(A=(0, 0, .25, 1), B=(.25, 0, .25, 1), T=(.5, .5, .5, .5), F=(.5, 0, .5, .5))   # shoots from the side, rosettes from above
SHADER = dict(translucency=.12)
GREEN, RUST, TWIG = (.036, .074, .029), (.150, .062, .026), (.150, .066, .030)


def blade(r):
    def f(back=False):
        col = np.array(RUST if back else GREEN) * r.uniform(.8, 1.25) * r.uniform(.95, 1.05, 3)
        return simple_leaf(r, col, lambda t: .125 * np.sin(np.pi * np.clip(t, 0, 1) ** .95) ** .48, veins=11, slope=.35, vein=.82 if not back else 1.0, mid=.62 if not back else 1.25, quilt=.016,
                           fold=-.10, bend=r.uniform(-.30, -.12), roll=.38, edge=.72 if not back else .45, mottled=.10)
    return f


def star(s, p, size, r, face):
    """Five-petalled flower with long stamens, turned toward `face` in the sheet plane."""
    for i in range(5):
        v, f, c = simple_leaf(r, np.array([.76, .77, .70]) * r.uniform(.92, 1.04), lambda t: .24 * np.sin(np.pi * np.clip(t, 0, 1) ** .8) ** .7, veins=3, vein=.98, mid=.92, quilt=.0, fold=.1, bend=-.1, na=9, nb=5, mottled=0)
        v[:, 0] *= 1; sprays.place(s, v, f, c, p + face * .4, i / 5 * TAU + face[0] * 40, .25, 0, size)
    for i in range(7):
        a = i / 7 * TAU + r.uniform(0, .5)
        e = p + face + np.array([np.cos(a), np.sin(a), .6]) * size * .75
        s.tube(np.stack([p + face * .5, e]), .0006, .0005, (.62, .64, .50), 3)
        ball(s, e, .0016, (.45, .36, .16), n=4)
    ball(s, p + face, .0042, (.22, .33, .10), n=6)


def shoot(s, cell, flower):
    r = s.r; x, y, w, h = cell
    main, ma, L = main_twig(s, cell, .80 if flower else .88, .04, .0058, .0034, TWIG)
    f = blade(r)
    n = 46
    for i in range(n):                                       # leaves sweep out and hang, the youngest stand up
        u = .16 + .84 * (i / (n - 1)) ** .9
        q, a = sprays.at(main, ma, u)
        sd = 1 if i % 2 else -1
        o = np.interp(u, [0, .75, .95, 1], [2.10, 1.70, 1.05, .45]) * r.uniform(.85, 1.12) * r.choice([1, 1, .55])
        sz = .150 * np.interp(u, [0, .3, .9, 1], [.75, 1, .95, .62]) * r.uniform(.85, 1.12)
        reach = abs(np.sin(o)) * sz
        sz *= min(1, (w / 2 - .008) / max(reach, 1e-3))
        back = r.random() < np.interp(u, [0, .8, 1], [.24, .12, .0])
        v, fc, c = f(back)
        sprays.place(s, v, fc, c, q + [0, 0, r.uniform(-.01, .03)], a + sd * o, r.normal(0, .15), r.normal(0, .5), sz)
    if flower:
        q = main[-1]
        for i in range(24):
            t = np.pi * (r.random() ** .7) * .62; b = r.uniform(0, TAU)
            d = np.array([np.sin(t) * np.cos(b), np.cos(t), np.sin(t) * np.sin(b)])
            e = q + d * [.080, .088, .080]
            s.tube(np.stack([q, e]), .0011, .0009, (.20, .20, .08), 4)
            star(s, e, .030, r, unit(d + [0, 0, .7]) * .008)


def rosette(s, cell, flower):
    r = s.r; x, y, w, h = cell; f = blade(r); q = np.array([x + w / 2, y + h / 2, 0])
    for ring, (n, sz, tilt) in enumerate(((9, .205, -.28), (8, .170, -.05), (6, .125, .25))):
        for i in range(n):
            v, fc, c = f(r.random() < .06 and ring == 0)
            sprays.place(s, v, fc, c, q + [0, 0, ring * .02], (i + r.uniform(-.2, .2)) / n * TAU + ring * .4, tilt, r.normal(0, .35), sz * r.uniform(.85, 1.1))
    if flower:
        for i in range(30):
            a, d = i * 2.39996, .088 * np.sqrt((i + .5) / 30)
            star(s, q + [np.cos(a) * d, np.sin(a) * d, .07 - d * .4], .031, r, np.array([np.cos(a) * d * .06, np.sin(a) * d * .06, .008]))


def sheet():
    s = Sheet(381)
    shoot(s, CELLS["A"], False); shoot(s, CELLS["B"], True); rosette(s, CELLS["T"], False); rosette(s, CELLS["F"], True)
    return s


def stem():
    return twig_bark(390, (58, 36, 24), (104, 66, 42), (140, 98, 66), 34, 9, peel=.30, peel_col=(118, 104, 90), relief=4, rough=.95)


def plant(seed, H, R, stems, kids):
    P = Plant(seed, CELLS, H, R, soft=.55, tile=.08); r = P.r; ph = r.uniform(0, TAU)
    for i in range(stems):
        a = ph + i * 2.4; q0 = (i / stems) ** .5
        l = P.limb(bend_limb(r, azimuth(a) * R * .55 * q0 - UP * .04, azimuth(a) * np.sin(.08 + .42 * q0) + UP * np.cos(.08 + .42 * q0), H * r.uniform(.48, .74) * (1.05 - .18 * q0), .0052, .0030, 7, 0, .35 * q0, .10), 4, 4)
        tips = [(l, 1.0)]
        for k in range(kids):
            q, d, _ = l.at(r.uniform(.35, .8))
            tips.append((P.limb(bend_limb(r, q, unit(d + azimuth(r.uniform(0, TAU)) * .85), H * r.uniform(.14, .27), .0032, .0024, 4, 0, .5, .08, 2), 3, 2), 1.0))
        for t, u in tips:
            q, d, _ = t.at(u); d = unit(d + UP * .5)
            fl = r.random() < .45; h = S * .92 * r.uniform(.8, 1.08)
            standing(P, q - d * h * .50, d, h, "B" if fl else "A", 2)
            face = unit(d + r.normal(0, .15, 3)); dd = unit(np.cross(face, azimuth(r.uniform(0, TAU))))
            P.card(q + d * h * (.22 if fl else .28), dd, face, .150, "F" if fl else "T", 2, 2, .5, cup=.35, soft=.4)
    return P


VARIANTS = {"labrador_tea_a": (lambda: plant(381, .85, .58, 22, 3), "Dense bog bush in flower"),
            "labrador_tea_b": (lambda: plant(382, .50, .36, 11, 3), "Small clump")}
