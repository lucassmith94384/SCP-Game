"""Red-osier dogwood, Cornus sericea. Many-stemmed thicket, 1-3 m, stems blood red with pale lenticels. Leaves opposite, 5-12 cm, oval with a drawn-out tip,
smooth edge, 5-7 pairs of veins that curve along the margin, pale below. Flat-topped white flower heads about 5 cm wide, then dull white berries 7 mm across."""
from plantlib import *
S, SIZE = .50, 2048
CELLS = dict(A=(0, 0, .5, 1), B=(.5, .5, .5, .5), C=(.5, 0, .5, .5))
GREEN, TWIG = (.050, .108, .028), (.250, .022, .026)


def blade(r):
    def f(back=False):
        col = np.array(GREEN if not back else (.130, .175, .110)) * r.uniform(.84, 1.2) * r.uniform(.95, 1.05, 3)
        return simple_leaf(r, col, lambda t: .245 * np.sin(np.pi * np.clip(t, 0, 1) ** .82) ** .78 * (1 - .35 * t ** 5), veins=5.5, slope=1.55, curve=1.9, vein=1.45, mid=1.6, quilt=.034, fold=.16, bend=r.uniform(-.28, -.08), edge=1.08)
    return f


def head(s, q, r, berries):
    """Flat-topped cluster on forking stalks."""
    for i in range(34 if not berries else 17):
        a, d = i * 2.39996, (.070 if not berries else .052) * np.sqrt((i + .5) / (34 if not berries else 17))
        e = q + np.array([np.cos(a) * d, .030 + np.sin(a) * d * .75, .05 - d * .2])
        s.tube(np.stack([q, q + (e - q) * [.6, .5, .6], e]), .0012, .0009, (.20, .10, .06) if berries else (.16, .20, .07), 4)
        if berries:
            s.rough = .5
            ball(s, e, .0115 * r.uniform(.85, 1.1), np.array([.60, .62, .58]) * r.uniform(.88, 1.08), .95, (r.uniform(-.4, .4), .5, .8), .2, shine=.42)
            s.rough = .72
        else:
            for k in range(4):
                v, f, c = simple_leaf(r, np.array([.74, .74, .64]) * r.uniform(.92, 1.04), lambda t: .22 * np.sin(np.pi * np.clip(t, 0, 1) ** .7) ** .8, veins=2, vein=.97, mid=.9, na=9, nb=5, bend=-.15, mottled=0)
                sprays.place(s, v, f, c, e, k / 4 * TAU + a, .15, 0, .0145)
            ball(s, e + [0, 0, .003], .0028, (.50, .44, .16), n=5)


def sheet():
    s = Sheet(421); r = s.r
    for name, cell in CELLS.items():
        x, y, w, h = cell
        main, ma, L = main_twig(s, cell, .84 if h > .6 else .70, .05, .0052, .0024, TWIG)
        leafy(s, cell, main, ma, L, .125, .165, blade(r), 60, .16 if h > .6 else .30, opposite=True, wood=TWIG, stalk=.13, taper=.25, end=name != "C", tilt=(-.18, .22))
        if name == "A":
            for k, d in enumerate((.24, .46, .66)):
                q, a = sprays.at(main, ma, d); sd = 1 if k % 2 else -1
                p, pa = sprays.path(r, q, a + sd * .70, .15, -sd * .4, 10, .05, .3)
                s.tube(p, .0030, .0018, TWIG)
                leafy(s, cell, p, pa, .15, .075, .115, blade(r), 58, .45, opposite=True, wood=TWIG, stalk=.12)
        q, a = sprays.at(main, ma, 1)
        if name == "B":
            for sd in (-1, 1):
                v, f, c = blade(r)(); sprays.place(s, v, f, c, q, sd * .95, -.1, 0, .150)
            head(s, q, r, False)
        if name == "C":
            for sd in (-1, 1):
                v, f, c = blade(r)(); sprays.place(s, v, f, c, q, sd * 1.05, -.1, 0, .160)
            head(s, q, r, True)
    return s


def stem():
    return twig_bark(430, (92, 14, 18), (142, 24, 28), (178, 46, 42), 20, 2, pits=20, pit_col=(206, 170, 140), relief=2.2, rough=.50, rings=2)


def plant(seed, H, R, stems, kids):
    P = Plant(seed, CELLS, H, R, soft=.5, tile=.16)
    shrub(P, stems, .0105, (.04, .52), kids, .40 * H ** .5, [("A", .44), ("B", .26), ("C", .30)], lift=.05, wob=.055, kid_ang=.70, first=.32, per=4, size=S * 1.02, card_ang=.75,
          droop=.13, face=.38, flat=.40, base=.14, segs=6, sides=5)
    return P


VARIANTS = {"dogwood_red_osier_a": (lambda: plant(421, 1.75, 1.05, 13, 5), "Full thicket, flowers and white berries, red stems"),
            "dogwood_red_osier_b": (lambda: plant(422, .90, .60, 9, 3), "Low regrowth, very red")}
