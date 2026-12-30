"""Rusty menziesia (false azalea), Menziesia ferruginea. Erect, straggly, 1.5-3 m, branches in tiers. Thin bluish-green
leaves 3-6 cm, widest past the middle, crowded into false whorls at the twig ends. Salmon bells 7 mm long hang from
last year's wood on stalks of 1-3 cm. Bark thin, red-brown, shredding."""
from plantlib import *
SIZE = 2048
S = .42
CELLS = dict(A=(0, 0, .5, 1), B=(.5, .5, .5, .5), C=(.5, 0, .5, .5))
GREEN, TWIG = (.044, .100, .046), (.125, .060, .030)


def blade(r):
    def f(back=False):
        col = np.array(GREEN if not back else (.105, .160, .105)) * r.uniform(.82, 1.2) * r.uniform(.94, 1.06, 3)
        # obovate: widest at 60 percent, tapering to the stalk, with a small point
        return simple_leaf(r, col, lambda t: .205 * np.sin(np.pi * np.clip(t, 0, 1) ** 1.35) ** .85 + .012 * (1 - t), veins=7, slope=.8, vein=1.25, mid=1.6, quilt=.016, fold=.20,
                           bend=r.uniform(-.30, -.05), teeth=30, tooth=.018, edge=1.12)
    return f


def whorl(s, cell, q, a, n, size, r):
    """False whorl: leaves around the twig end, foreshortened where they point at the viewer."""
    f = blade(r); x, y, w, h = cell
    for i, o in enumerate(np.linspace(-2.05, 2.05, n)):
        ang = a + o + r.normal(0, .10)
        sz = size * (1 - .22 * abs(o) / 2) * r.uniform(.85, 1.12)
        tip = q + np.array([np.sin(ang), np.cos(ang), 0]) * sz
        over = max(tip[0] - (x + w - .006), x + .006 - tip[0], tip[1] - (y + h - .006), y + .004 - tip[1], 0)
        v, fc, c = f()
        sprays.place(s, v, fc, c, q + [0, 0, .004 * i % .02], ang, r.normal(.12, .22), r.normal(0, .30), max(sz - over * 1.1, sz * .4))
    for i in range(3):                                       # small new leaves in the middle
        v, fc, c = f()
        sprays.place(s, v, fc, c * 1.25, q + [0, 0, .03], a + r.normal(0, .8), .65, r.normal(0, .3), size * .48)


def bells(s, q, r, n):
    for i in range(n):
        o = (i - (n - 1) / 2) / max(n - 1, 1)
        st, _ = sprays.path(r, q, np.pi + o * 1.9, .055 * r.uniform(.8, 1.2), -o * 1.7, 9, .02, .5)
        st[:, 2] += .03
        s.tube(st, .0011, .0012, (.20, .085, .045), 4)
        col = np.array([.52, .200, .125]) * r.uniform(.85, 1.15)
        t = np.linspace(0, 1, 12)                            # urn: swollen, then a narrow mouth with small lobes
        rad = .0098 * (np.sin(np.pi * np.clip(t * .93 + .07, 0, 1)) ** .55 * .85 + .28)
        th = np.linspace(0, TAU, 17)
        v = np.stack([rad[:, None] * np.cos(th), -t[:, None] * .026 * np.ones(17), rad[:, None] * np.sin(th)], -1) + st[-1]
        k = (.85 + .25 * np.sin(th * 4)[None] * .3 + .25 * t[:, None])[..., None]
        tint = np.array([1.0, 1 + .0, 1.0]) * (1 - t[:, None, None] * 0) + np.array([.05, .55, .35]) * t[:, None, None] ** 3
        s.add(v.reshape(-1, 3), grid_faces(12, 17), (col * k * tint).reshape(-1, 3))


def sheet():
    s = Sheet(321); r = s.r
    for name, cell in CELLS.items():
        x, y, w, h = cell
        main, ma, L = main_twig(s, cell, .80 if h > .6 else .66, .09, .0046, .0024, TWIG)
        size = .125
        ends = [(1.0, None)]
        for k, d in enumerate(np.linspace(.20, .74, 5) if h > .6 else [.36]):
            q, a = sprays.at(main, ma, d); sd = 1 if k % 2 else -1
            K = min(.17, w * .33) * r.uniform(.85, 1.15)
            p, pa = sprays.path(r, q, a + sd * r.uniform(.8, 1.0), K, -sd * .5, 10, .10, r.uniform(-.1, .3))
            s.tube(p, .0032, .0018, TWIG)
            whorl(s, cell, p[-1], pa[-1], 6, size * .88, r)
        if name == "C":
            for d in (.30, .62, .93):
                q, _ = sprays.at(main, ma, d); bells(s, q, r, 4)
        whorl(s, cell, main[-1], ma[-1], 8, size, r)
    return s


def stem():
    return twig_bark(330, (70, 40, 26), (124, 78, 50), (160, 118, 84), 34, 4, peel=.55, peel_col=(150, 104, 72), relief=5, rough=.82)


def plant(seed, H, R, stems, kids):
    P = Plant(seed, CELLS, H, R, soft=.5, tile=.16)
    shrub(P, stems, .0125 * H ** .5, (.04, .38), kids, .34, [("A", .40), ("B", .34), ("C", .26)], lift=.10, wob=.13, kid_ang=1.05, first=.30, per=4, size=S * 1.05, card_ang=.85,
          droop=.12, face=.40, flat=.50, segs=6)
    return P


VARIANTS = {"menziesia_rusty_a": (lambda: plant(321, 2.0, 1.1, 9, 9), "Tall and straggly, branches in tiers, in flower"),
            "menziesia_rusty_b": (lambda: plant(322, 1.15, .75, 7, 6), "Younger, half height")}
