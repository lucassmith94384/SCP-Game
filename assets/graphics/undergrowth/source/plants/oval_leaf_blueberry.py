"""Oval-leaf blueberry, Vaccinium ovalifolium. To about 1.5 m, airy and layered. Thin angled zigzag twigs, red when
young and grey when old. Leaves oval, blunt at both ends, smooth-edged, 2.5-4 cm. Single blue-black berries with a pale bloom."""
from plantlib import *
SIZE = 2048
S = .40                                                      # metres per sheet height
CELLS = dict(A=(0, 0, .5, 1), B=(.5, .5, .5, .5), C=(.5, 0, .5, .5))
GREEN, TWIG = (.052, .104, .034), (.150, .042, .026)


def blade(r):
    def f(back):
        col = np.array(GREEN if not back else (.115, .165, .085)) * r.uniform(.8, 1.22) * r.uniform(.94, 1.06, 3)
        return simple_leaf(r, col, lambda t: .30 * np.sin(np.pi * np.clip(t, 0, 1) ** .92) ** .62, veins=6, slope=.75, vein=1.22, mid=1.45, quilt=.012, fold=.16, bend=r.uniform(-.2, 0), edge=1.1)
    return f


def sheet():
    s = Sheet(301); r = s.r
    for name, (x, y, w, h) in CELLS.items():
        cell = (x, y, w, h)
        main, ma, L = main_twig(s, cell, .92, .13, wood=TWIG)
        leafy(s, cell, main, ma, L, .040, .082, blade(r), 56, .06 if h < .6 else .14, wood=TWIG)
        for k, d in enumerate(np.linspace(.10, .80, 11 if h > .6 else 5)):
            q, a = sprays.at(main, ma, d); sd = 1 if k % 2 else -1
            K = min(.30 * h ** .5, w * .47) * (1.15 - .6 * d) * r.uniform(.85, 1.1)
            p, pa = sprays.path(r, q, a + sd * r.uniform(.75, .95), K, -sd * .45, 12, .12, r.uniform(-.2, .3))
            s.tube(p, .0024, .0011, TWIG)
            leafy(s, cell, p, pa, K, .036, .076, blade(r), 58, .16, wood=TWIG)
        if name == "C":                                      # berries hang below the twig, one per leaf joint
            for d in np.linspace(.22, .80, 6):
                q, a = sprays.at(main, ma, d); sd = r.choice([-1, 1])
                st, _ = sprays.path(r, q, a + sd * 1.7, .022, sd * .6, 5, .02, .9)
                s.tube(st, .0012, .0015, (.12, .13, .05), 4)
                ball(s, st[-1] + [0, -.007, .035], .0125, np.array([.070, .095, .185]) * r.uniform(.8, 1.15), .94, (.2, -.75, .6), .25)
    return s


def stem():
    return twig_bark(310, (66, 40, 33), (106, 78, 66), (142, 128, 117), 30, 3, peel=.35, peel_col=(138, 132, 124), relief=3.5, rough=.78)


def plant(seed, H, R, stems, kids):
    P = Plant(seed, CELLS, H, R, soft=.5)
    shrub(P, stems, .0095, (.06, .46), kids, .27 * H ** .7, [("A", .38), ("B", .38), ("C", .24)], lift=-.12, wob=.09, kid_ang=1.0, first=.22, per=5, size=S * 1.05,
          card_ang=.80, droop=.17, face=.34, flat=.65)
    return P


VARIANTS = {"blueberry_oval_leaf_a": (lambda: plant(301, 1.35, .95, 12, 6), "Full-grown, airy and layered, with berries"),
            "blueberry_oval_leaf_b": (lambda: plant(302, .72, .60, 9, 4), "Low, browsed by deer")}
