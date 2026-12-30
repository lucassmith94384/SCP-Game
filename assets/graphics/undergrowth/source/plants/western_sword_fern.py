"""Western sword fern, Polystichum munitum. Evergreen crown of stiff, arching, glossy dark fronds, 0.6-1.2 m by 10-20 cm. Once divided: about 40 pairs of narrow,
finely toothed, slightly curved leaflets of 6-10 cm, each with an ear at the upper base. Stalks and midribs shaggy with brown scales. Last year's fronds hang dead below."""
from plantlib import *
SIZE = 1024
CELLS = dict(F1=(0, 0, .235, 1), F2=(.24, 0, .235, 1), DEAD=(.48, 0, .235, 1), CR=(.73, 0, .20, .42))
SHADER = dict(underside="Color(1.10, 1.08, 0.86, 1)", translucency=.18)
GREEN, RIB, SCALE = (.027, .078, .024), (.120, .150, .050), (.170, .085, .035)


def pinna(r, col, side):
    """Little sword: the ear is on the side that faces the frond tip."""
    v, f, c = simple_leaf(r, col, lambda t: .074 * (1 - t ** 2.4) ** .9 + .004, veins=16, slope=.10, vein=1.14, mid=1.45, quilt=.004, fold=.30, bend=r.uniform(-.14, .02), teeth=24, tooth=.16, na=73, nb=9)
    t = v[:, 1]; up = v[:, 0] * -side > 0
    v[up, 0] *= 1 + 1.7 * np.exp(-((t[up] - .055) / .040) ** 2)
    v[~up, 0] *= np.clip(t[~up] / .07, .25, 1)               # the lower base is cut away
    v[:, 0] += -side * .10 * t ** 2                          # sickle curve toward the tip
    return v, f, c


def one(s, cell, green, rib, half, dead=False):
    r = s.r; x, y, w, h = cell
    main, ma, L = main_twig(s, cell, .975, .012, .0042, .0010, rib, 40)
    n = 43
    for i in range(n):
        u = .175 + .815 * (i / (n - 1)) ** 1.04
        t = (u - .175) / .815
        ln = half * (1 - t) ** .62 * np.interp(t, [0, .10, .25], [.72, .90, 1.0]) + .004
        for sd in (-1, 1):
            q, a = sprays.at(main, ma, u + sd * .004)
            col = np.array(green) * r.uniform(.82, 1.2) * (1 + .35 * t ** 3) * r.uniform(.96, 1.04, 3)
            if dead and r.random() < .14:
                continue
            v, f, c = pinna(r, col, sd)
            lie = np.interp(t, [0, .5, 1], [1.62, 1.42, .75]) + r.normal(0, .035 if not dead else .16)
            sprays.place(s, v, f, c, q + [0, 0, .003 + .002 * (sd > 0)], a + sd * lie, r.normal(-.08, .10 if not dead else .35), r.normal(0, .20 if not dead else .7), ln * r.uniform(.93, 1.05))
    scales(s, main, ma, 520, .015, .0042, SCALE, (.36, .20, .09), .8, (0, .22))
    scales(s, main, ma, 420, .007, .0020, SCALE, (.30, .17, .08), .7, (.2, .9))


def sheet():
    s = Sheet(441, .46)
    one(s, CELLS["F1"], GREEN, RIB, .108)
    one(s, CELLS["F2"], np.array(GREEN) * (1.2, 1.12, 1.1), RIB, .100)
    s.rough = .88
    one(s, CELLS["DEAD"], (.170, .092, .040), (.130, .070, .032), .098, True)
    fiddlehead(s, CELLS["CR"], (.085, .130, .045), SCALE)
    return s


def stem():
    return twig_bark(450, (46, 26, 15), (96, 58, 32), (150, 98, 56), 30, 8, peel=.4, peel_col=(128, 82, 46), relief=5, rough=.92)


def plant(seed, fronds, length, dead):
    P = Plant(seed, CELLS, length * .75, length * .85, soft=.3, tile=.08); r = P.r
    P.limb(Limb([[0, 0, -.06], [0, 0, .03], [0, 0, .07]], [length * .085, length * .07, length * .02]), 7, 2)   # crown
    ph = r.uniform(0, TAU)
    for i in range(fronds):                                  # young fronds upright in the middle, older ones arch outward
        t = (i + .5) / fronds
        a = ph + i * 2.39996 + r.normal(0, .12)
        pit = np.interp(t, [0, .3, 1], [1.38, 1.12, .52]) + r.normal(0, .07)
        frond(P, azimuth(a) * length * (.015 + .05 * t) + UP * .03, a, pit, length * np.interp(t, [0, .35, 1], [.78, 1.05, .92]) * r.uniform(.9, 1.08), "F1" if r.random() < .6 else "F2",
              arch=np.interp(t, [0, 1], [.75, 1.15]) * r.uniform(.8, 1.2), late=1.5, nu=4, nv=8, fold=.10, hang=.10, sway=r.normal(0, .18), twist=r.normal(0, .30), stipe=.17, r0=.0030)
    for i in range(dead):
        a = ph + i * TAU / dead + r.normal(0, .3)
        frond(P, azimuth(a) * length * .06 + UP * .02, a, r.uniform(.0, .30), length * r.uniform(.65, .9), "DEAD", arch=r.uniform(.35, .6), late=.7, nu=2, nv=5, fold=-.1, hang=.2, sway=r.normal(0, .4), twist=r.normal(0, .5), stipe=0)
    for i in range(3):
        a = r.uniform(0, TAU)
        standing(P, azimuth(a) * length * .03 + UP * .02, UP + azimuth(a) * .15, length * r.uniform(.20, .32), "CR", 2)
    return P


VARIANTS = {"fern_sword_a": (lambda: plant(441, 38, 1.05, 8), "Old crown, waist-high, dead fronds around the foot"),
            "fern_sword_b": (lambda: plant(442, 17, .68, 4), "Younger, knee-high")}
