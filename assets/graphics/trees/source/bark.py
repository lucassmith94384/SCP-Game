"""Paints the tileable 2K bark sets: albedo (sRGB), normal (OpenGL, Y+), orm (R occlusion, G roughness, B metallic).

python bark.py [species ...]
"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates, gaussian_filter

N = 2048
OUT = Path(__file__).resolve().parent.parent / "textures"
yy, xx = np.mgrid[0:N, 0:N].astype(np.float32) / N        # row 0 is the top of the tile


def norm(a, lo=1, hi=99):
    p, q = np.percentile(a[::8, ::8], [lo, hi])
    return np.clip((a - p) / (q - p), 0, 1).astype(np.float32)


def smooth(a, lo, hi):
    t = np.clip((a - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def noise(seed, fx, fy, beta=2.0, hi=None):
    """Tileable noise, about fx by fy features per tile, falling off as 1/f^beta above that."""
    rng = np.random.default_rng(seed)
    spec = np.fft.rfft2(rng.standard_normal((N, N)).astype(np.float32))
    ky = np.fft.fftfreq(N, 1 / N)[:, None] / fy
    kx = np.fft.rfftfreq(N, 1 / N)[None, :] / fx
    k = np.sqrt(kx * kx + ky * ky)
    filt = np.where(k < 1, k ** 2, np.maximum(k, 1e-6) ** -beta)
    if hi:
        filt *= np.exp(-(k / hi) ** 2)
    filt[0, 0] = 0
    a = np.fft.irfft2(spec * filt, s=(N, N)).astype(np.float32)
    return a / a.std()


def warp(a, dx, dy):
    return map_coordinates(a, [(yy + dy) * N, (xx + dx) * N], order=1, mode="grid-wrap").astype(np.float32)


def cells(seed, nx, ny, jitter=0.9, dx=0, dy=0):
    """Tileable stretched Voronoi: distance to the border (in cell widths), a random value per cell, offset inside it."""
    rng = np.random.default_rng(seed)
    gy, gx = np.mgrid[0:ny, 0:nx]
    px = (gx + 0.5 * (gy % 2) + 0.5 + (rng.random(gx.shape) - 0.5) * jitter).ravel()
    py = (gy + 0.5 + (rng.random(gx.shape) - 0.5) * jitter).ravel()
    val = rng.random(px.size).astype(np.float32)
    P, V = [], []
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            P.append(np.c_[px + ox * nx, py + oy * ny]); V.append(val)
    P, V = np.concatenate(P), np.concatenate(V)
    keep = (P[:, 0] > -3) & (P[:, 0] < nx + 3) & (P[:, 1] > -3) & (P[:, 1] < ny + 3)
    P, V = P[keep], V[keep]
    q = np.c_[(((xx + dx) % 1) * nx).ravel(), (((yy + dy) % 1) * ny).ravel()]
    d, i = cKDTree(P).query(q, k=2, workers=-1)
    a, b = P[i[:, 0]], P[i[:, 1]]
    m, e = (a + b) / 2, b - a
    border = np.abs(((q - m) * e).sum(1)) / np.maximum(np.linalg.norm(e, axis=1), 1e-6)
    s = lambda v: v.reshape(N, N).astype(np.float32)
    return s(border), s(V[i[:, 0]]), s(q[:, 0] - a[:, 0]), s(q[:, 1] - a[:, 1])


def ramp(t, stops):
    pos = [s[0] for s in stops]
    col = np.array([s[1] for s in stops], np.float32)
    return np.stack([np.interp(t, pos, col[:, c]) for c in range(3)], -1).astype(np.float32)


def mix(a, b, t):
    return a + (np.asarray(b, np.float32) - a) * t[..., None]


# Each recipe returns: height 0..1, albedo 0..255, relief strength, roughness 0..1

def spruce():
    """Sitka spruce: thin, loose, roundish scales, purplish grey over red-brown."""
    wx, wy = noise(1, 6, 6, 2.2) * .006, noise(2, 6, 6, 2.2) * .006
    fx, fy = noise(3, 40, 40, 2) * .0018, noise(4, 40, 40, 2) * .0018
    b1, v1, ox1, oy1 = cells(5, 15, 11, .95, wx + fx, wy + fy)
    b2, v2, ox2, oy2 = cells(6, 31, 23, .95, wx - fx, wy + fy)
    big = smooth(b1, .0, .10) * (.45 + .55 * v1) + (oy1 * .30 + ox1 * (v1 - .5) * .5) * smooth(b1, 0, .1)
    small = smooth(b2, .0, .13) * (.35 + .65 * v2) + oy2 * .28 * smooth(b2, 0, .13)
    peeled = smooth(noise(7, 5, 4, 1.6), .1, 1.0)
    h = big * (1 - .75 * peeled) + small * (.38 + .35 * peeled)
    h = norm(h + noise(8, 9, 5, 2) * .06 + noise(9, 120, 90, 1.5) * .025, .5, 99.5)
    t = norm(h * .7 + v2 * .16 + v1 * .16 + noise(10, 25, 25, 1.4) * .05)
    c = ramp(t, [(0, (30, 23, 20)), (.25, (66, 50, 43)), (.55, (104, 90, 82)), (.8, (134, 124, 117)), (1, (163, 156, 149))])
    c = mix(c, (112, 72, 54), peeled * .38 * (1 - t))
    lich = smooth(noise(11, 14, 14, 1.3), 1.2, 2.0) * smooth(h, .45, .8)
    c = mix(c, (146, 156, 134), lich * .6)
    return h, c, 9, .80 + .14 * (1 - h) - .05 * lich


def hemlock():
    """Western hemlock: narrow flat-topped ridges, shallow interlaced furrows, russet to grey-brown."""
    wx = noise(21, 5, 3, 2.3) * .011 + noise(22, 30, 14, 2) * .0028
    wy = noise(23, 6, 5, 2) * .015
    b, v, ox, oy = cells(24, 19, 5, .95, wx, wy)
    ridge = smooth(b, .02, .30)
    b2, v2, _, oy2 = cells(25, 34, 17, .95, wx * 1.1, wy)
    flake = smooth(b2, 0, .12) * (.5 + .5 * v2) + oy2 * .22
    h = ridge * (.60 + .22 * v) + flake * .26 * (.35 + ridge * .65) + noise(26, 60, 12, 1.7) * .025 + noise(27, 150, 90, 1.5) * .014
    h = norm(h, .5, 99.6)
    t = norm(h * .75 + v2 * .2 + noise(28, 12, 6, 1.5) * .06)
    c = ramp(t, [(0, (32, 21, 16)), (.3, (76, 52, 40)), (.6, (112, 88, 72)), (.85, (138, 120, 105)), (1, (160, 146, 131))])
    red = smooth(noise(29, 7, 4, 1.6), .2, 1.4)
    c = mix(c, (116, 80, 60), red * .20)
    moss = smooth(noise(30, 6, 5, 1.5), 1.0, 2.1)
    c = mix(c, (70, 80, 44), moss * .6)
    return h, c, 13, .84 + .12 * (1 - h) + .04 * moss


def pine():
    """Shore pine: dark, deeply furrowed, thick corky blocks topped with small flakes."""
    wx = noise(41, 6, 5, 2.2) * .010 + noise(42, 34, 26, 2) * .0030
    wy = noise(43, 6, 5, 2.2) * .012 + noise(44, 34, 26, 2) * .0024
    b, v, ox, oy = cells(45, 11, 8, .9, wx, wy)
    block = smooth(b, .03, .24)
    b2, v2, ox2, oy2 = cells(46, 33, 30, .95, wx, wy)
    fl = smooth(b2, 0, .10) * (.4 + .6 * v2) + oy2 * .25 + ox2 * (v2 - .5) * .4
    h = block * (.62 + .24 * v) + fl * .24 * (.25 + .75 * block) + noise(47, 100, 80, 1.5) * .02
    h = norm(h, .5, 99.6)
    t = norm(h * .68 + v2 * .24 + noise(48, 20, 18, 1.5) * .06)
    c = ramp(t, [(0, (20, 16, 14)), (.3, (54, 42, 35)), (.6, (92, 75, 63)), (.85, (124, 107, 92)), (1, (152, 137, 120))])
    c = mix(c, (134, 88, 58), smooth(noise(49, 16, 14, 1.4), .7, 1.9) * block * .45)
    return h, c, 17, .86 + .10 * (1 - h)


def fibres(seed, n, stretch, wx, wy):
    """Long interlacing vertical strips."""
    a = warp(noise(seed, n, n / stretch, 1.5), wx, wy)
    b = warp(noise(seed + 1, n * 1.7, n / stretch * 1.4, 1.5), wx * .8, wy)
    return norm(1 - np.abs(a) * .7), norm(b)


def redcedar():
    """Western redcedar: long stringy fibrous strips, cinnamon weathering to silver grey."""
    wx = noise(61, 4, 2, 2.4) * .014 + noise(62, 16, 5, 2.2) * .0035
    b, v, ox, oy = cells(63, 17, 2, .95, wx, noise(64, 6, 3, 2) * .03)
    strip = smooth(b, .0, .26) * (.55 + .45 * v) + ox * (v - .5) * .5
    f1, f2 = fibres(65, 34, 22, wx, 0)
    f3, _ = fibres(67, 95, 30, wx, 0)
    h = norm(strip * .55 + f1 * .26 + f2 * .16 + f3 * .13 + noise(69, 220, 14, 1.4) * .012, .5, 99.6)
    t = norm(h * .6 + f2 * .2 + f3 * .14 + v * .16)
    c = ramp(t, [(0, (36, 22, 16)), (.3, (86, 55, 40)), (.6, (124, 90, 70)), (.85, (150, 126, 108)), (1, (174, 158, 142))])
    c = mix(c, (138, 138, 132), smooth(noise(70, 5, 2, 1.7), .0, 1.7) * .50 * smooth(h, .3, .8))
    c = mix(c, (74, 82, 46), smooth(noise(71, 6, 3, 1.5), 1.2, 2.3) * .55)
    return h, c, 12, .86 + .08 * (1 - h)


def yellowcedar():
    """Alaska yellow-cedar: ash-grey, shaggy narrow strips lifting at the ends."""
    wx = noise(81, 4, 2, 2.4) * .012 + noise(82, 20, 7, 2.2) * .0040
    b, v, ox, oy = cells(83, 21, 5, .98, wx, noise(84, 8, 4, 2) * .03)
    lift = smooth(np.abs(oy), .15, .65) * v
    strip = smooth(b, .0, .20) * (.40 + .45 * v + .35 * lift) + ox * (v - .5) * .5
    f1, f2 = fibres(85, 42, 14, wx, 0)
    h = norm(strip * .62 + f1 * .22 + f2 * .16 + noise(87, 180, 18, 1.4) * .012, .5, 99.6)
    t = norm(h * .62 + f2 * .2 + v * .18)
    c = ramp(t, [(0, (32, 27, 23)), (.3, (80, 71, 63)), (.6, (122, 115, 106)), (.85, (152, 147, 139)), (1, (178, 174, 166))])
    c = mix(c, (118, 92, 70), smooth(noise(88, 9, 4, 1.6), .5, 1.8) * .40)
    return h, c, 13, .85 + .09 * (1 - h)


def maple():
    """Douglas maple: thin, smooth, grey with a red-brown cast, fine splits, lenticels and lichen."""
    wx, wy = noise(101, 5, 3, 2.3) * .010, noise(102, 5, 5, 2.2) * .010
    base = noise(103, 7, 4, 2.2) * .10 + warp(noise(104, 40, 9, 1.8), wx, wy) * .035
    b, v, ox, oy = cells(105, 14, 4, .98, wx + noise(106, 40, 14, 2) * .003, wy)
    split = (1 - smooth(b, .0, .05)) * smooth(noise(107, 10, 5, 1.6), -.1, 1.0)
    bl, vl, lx, ly = cells(108, 46, 58, .95, wx, wy)
    lent = np.exp(-((lx / .30) ** 2 + (ly / .10) ** 2)) * (vl > .72)
    h = norm(base + .5 - split * .42 + lent * .16 + noise(109, 200, 120, 1.4) * .008, .1, 99.8)
    t = norm(noise(110, 9, 5, 1.7) * .5 + noise(111, 50, 20, 1.5) * .22 + v * .4)
    c = ramp(t, [(0, (84, 70, 62)), (.4, (112, 99, 90)), (.75, (136, 126, 117)), (1, (156, 149, 139))])
    c = mix(c, (44, 32, 27), np.clip(split * .95, 0, 1))
    c = mix(c, (146, 116, 94), lent * .6)
    lich = smooth(noise(112, 9, 9, 1.25), .9, 1.5)
    c = mix(c, (158, 166, 146), lich * .62)
    return h, c, 6, .66 + .18 * split + .12 * lich


def hickory():
    """Shagbark hickory: long hard plates, attached mid-length, both ends curling free."""
    wx = noise(121, 4, 3, 2.3) * .010 + noise(122, 26, 12, 2) * .0024
    wy = noise(123, 7, 6, 2) * .020 + noise(124, 60, 30, 1.9) * .0030
    b, v, ox, oy = cells(125, 8, 3, .95, wx, wy)
    b2, v2, ox2, oy2 = cells(126, 13, 4, .95, wx + .3, wy + .2)
    curl = smooth(np.abs(oy), .1, .62)
    top = smooth(b, .015, .075) * (.42 + .25 * v + .50 * curl + ox * (v - .5) * .5)
    under = smooth(b2, .01, .10) * (.18 + .24 * v2 + .2 * smooth(np.abs(oy2), .1, .6))
    h = np.maximum(top * (v > .22), under)
    grain = warp(noise(127, 70, 7, 1.6), wx, wy)
    h = norm(h + grain * .022 + noise(128, 140, 60, 1.5) * .010, .5, 99.7)
    t = norm(h * .55 + v * .22 + grain * .06 + noise(129, 14, 7, 1.6) * .06)
    c = ramp(t, [(0, (30, 26, 23)), (.3, (76, 69, 63)), (.6, (114, 107, 99)), (.85, (142, 136, 127)), (1, (166, 160, 150))])
    c = mix(c, (128, 106, 84), smooth(noise(130, 9, 5, 1.6), .5, 1.8) * .32)
    return h, c, 19, .82 + .12 * (1 - h)


RECIPES = dict(sitka_spruce=spruce, western_hemlock=hemlock, shore_pine=pine, western_redcedar=redcedar,
               yellow_cedar=yellowcedar, douglas_maple=maple, shagbark_hickory=hickory)


def save(a, name):
    Image.fromarray(np.clip(a + .5, 0, 255).astype(np.uint8)).save(OUT / f"{name}.png", optimize=True)


def paint(name):
    h, c, relief, rough = RECIPES[name]()
    hs = gaussian_filter(h, .7, mode="wrap")
    dx = (np.roll(hs, -1, 1) - np.roll(hs, 1, 1)) * relief
    up = (np.roll(hs, 1, 0) - np.roll(hs, -1, 0)) * relief
    n = np.stack([-dx, -up, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    ao = np.ones_like(h)
    for s, k in ((4, 1.1), (14, 1.0), (45, .7)):
        ao *= 1 - np.clip(gaussian_filter(h, s, mode="wrap") - h, 0, 1) * k
    ao = np.clip(ao, .12, 1)
    c = c * (.62 + .38 * ao[..., None]) * .92
    save(c, f"bark_{name}_albedo")
    save(n * 127.5 + 127.5, f"bark_{name}_normal")
    save(np.stack([ao * 255, np.clip(rough, 0, 1) * 255, np.zeros_like(h)], -1), f"bark_{name}_orm")
    return h, c, n, ao


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for s in sys.argv[1:] or RECIPES:
        h, c, n, ao = paint(s)
        print(s, "seam", float(np.abs(h[:, 0] - h[:, -1]).mean()), "inside", float(np.abs(h[:, 5] - h[:, 6]).mean()), flush=True)
