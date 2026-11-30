"""E16 environment generators, same voxel format (AIR / SOLID / STAIR), same route and object table as generator_v2
(objects placed by generator_v2.place_objects, so the guarantee and checker need no change).
- caves: 3 to 6 noise-shaped chambers on 2 or 3 height tiers, uneven floors (smooth noise height map, steps of at most
  one cell), ceilings 4 to 7 high, joined by winding 1- or 2-wide tunnels that slope between floor heights (no
  rectangular rooms, no STAIR blocks).
- towers: 1 or 2 tall towers of 4 to 7 stacked floors (spacing 4), every floor joined to the next by a 1-wide straight
  STAIR flight, optional inner wall with one gap per floor, and a bridge corridor between two towers; start on the
  bottom floor, goal on the top floor.
python -c "from ugen.generator_env import sample_env; print(len(sample_env('caves', 5, 0)))" """
import numpy as np
from scipy import ndimage
from .voxels import AIR, SOLID, STAIR
from .objects import World
from .generator_v2 import place_objects
from .route import waypoints

NW = 32                                    # waypoint slots in the sequence format

DIRS = ((0, 1), (0, -1), (1, 0), (-1, 0))


def _smooth(rng, shape, sigma):
    f = ndimage.gaussian_filter(rng.standard_normal(shape), sigma, mode="wrap"); return f / (f.std() + 1e-9)


def _walk_cells(g, mask_yx=None):
    w = World(g); D = g.shape[0]
    return [(z, y, x) for z, y, x in zip(*np.nonzero(g == AIR)) if (mask_yx is None or mask_yx[y, x]) and w.walkable((int(z), int(y), int(x)), 0)]


def cave_structure(rng, D=32):
    g = np.full((D, D, D), SOLID, np.int8); tiers = [int(rng.integers(2, 5)), int(rng.integers(12, 16)), int(rng.integers(21, 23))]
    tiers = tiers[:int(rng.choice([2, 3]))]; n = int(rng.integers(3, 7))
    hmap = np.round(0.9 * _smooth(rng, (D, D), 4.0)).astype(int)            # uneven floor, slope mostly <= 1 per cell
    ceil = 4 + np.round(1.5 + 1.5 * _smooth(rng, (D, D), 2.5)).clip(0, 3).astype(int)
    ch = []
    for i in range(n):
        tz = tiers[i % len(tiers)] if i < len(tiers) else tiers[int(rng.integers(len(tiers)))]
        cy, cx = int(rng.integers(5, D - 5)), int(rng.integers(5, D - 5)); r = rng.uniform(3.0, 6.5)
        yy, xx = np.mgrid[:D, :D]; ang = np.arctan2(yy - cy, xx - cx)
        rr = r * (1 + 0.35 * np.sin(int(rng.integers(2, 5)) * ang + rng.uniform(0, 6.3)))   # lumpy outline
        m = (np.hypot(yy - cy, xx - cx) <= rr) & (yy >= 1) & (yy < D - 1) & (xx >= 1) & (xx < D - 1)
        for y, x in zip(*np.nonzero(m)):
            f = int(np.clip(tz + hmap[y, x], 1, D - 9)); g[f:f + ceil[y, x], y, x] = AIR
        ch.append((tz, cy, cx, m))
    order = list(range(n)); rng.shuffle(order)
    for a, b in zip(order[:-1], order[1:]):                                 # a winding tunnel between consecutive chambers
        (za, ya, xa, _), (zb, yb, xb, _) = ch[a], ch[b]
        fa = int(np.clip(za + hmap[ya, xa], 1, D - 9)); fb = int(np.clip(zb + hmap[yb, xb], 1, D - 9))
        path = [(ya, xa)]; y, x = ya, xa
        while (y, x) != (yb, xb) and len(path) < 200:                   # straight runs of 3 to 6 cells, some sideways
            if rng.random() < 0.2: dy, dx = DIRS[int(rng.integers(4))]
            elif rng.random() < abs(yb - y) / max(1, abs(yb - y) + abs(xb - x)): dy, dx = int(np.sign(yb - y)), 0
            else: dy, dx = 0, int(np.sign(xb - x))
            for _ in range(int(rng.integers(3, 7))):
                if (y, x) == (yb, xb) or (dy and y == yb and dx == 0) or (dx and x == xb and dy == 0): break
                y, x = int(np.clip(y + dy, 1, D - 2)), int(np.clip(x + dx, 1, D - 2)); path.append((y, x))
        if abs(fb - fa) > len(path) - 2: return None                       # too steep to walk
        wd = int(rng.choice([1, 2]))
        for i, (y, x) in enumerate(path):
            f = int(round(fa + (fb - fa) * i / max(1, len(path) - 1)))
            for dy in range(wd):
                for dx in range(wd):
                    if y + dy < D - 1 and x + dx < D - 1: g[f:f + 3, y + dy, x + dx] = AIR; g[f - 1, y + dy, x + dx] = SOLID   # tunnel floor
    lo, hi = min(ch, key=lambda c: c[0]), max(ch, key=lambda c: c[0])
    first = _walk_cells(g, lo[3]); last = _walk_cells(g, hi[3]); allc = _walk_cells(g)
    return g, first, last, allc, len(tiers)


def tower_structure(rng, D=32):
    g = np.full((D, D, D), SOLID, np.int8); nt = int(rng.choice([1, 2])); F = int(rng.integers(4, 8)); sp = 4
    floors = [1 + sp * i for i in range(F)]
    if floors[-1] + 3 > D - 1: return None
    towers = []
    for t in range(nt):
        for _ in range(50):
            h, w = int(rng.integers(8, 15)), int(rng.integers(8, 15)) if nt == 1 else int(rng.integers(7, 12))
            ry, rx = int(rng.integers(1, D - 1 - h)), int(rng.integers(1, D - 1 - w))
            if all(ry + h + 2 <= oy or oy + oh + 2 <= ry or rx + w + 2 <= ox or ox + ow + 2 <= rx for oy, ox, oh, ow in towers): break
        else: return None
        towers.append((ry, rx, h, w))
    stairs_cols = set()
    for ti, (ry, rx, h, w) in enumerate(towers):
        tf = floors if ti == 0 else floors[:int(rng.integers(2, F + 1))]
        for f in tf:
            g[f:f + 3, ry:ry + h, rx:rx + w] = AIR
            if rng.random() < 0.5:                                         # inner wall with one gap: a chokepoint
                if rng.random() < 0.5:
                    x0 = int(rng.integers(rx + 2, rx + w - 2)); g[f:f + 3, ry:ry + h, x0] = SOLID; g[f:f + 2, int(rng.integers(ry, ry + h)), x0] = AIR
                else:
                    y0 = int(rng.integers(ry + 2, ry + h - 2)); g[f:f + 3, y0, rx:rx + w] = SOLID; g[f:f + 2, y0, int(rng.integers(rx, rx + w))] = AIR
        for a, b in zip(tf[:-1], tf[1:]):                                  # one straight flight per floor
            for _ in range(100):
                dy, dx = DIRS[int(rng.integers(4))]; ys, xs = int(rng.integers(ry, ry + h)), int(rng.integers(rx, rx + w))
                cells = [(ys + i * dy, xs + i * dx) for i in range(sp)]; ends = [(ys - dy, xs - dx), (ys + sp * dy, xs + sp * dx)]
                if all(ry <= y < ry + h and rx <= x < rx + w for y, x in cells + ends) and not (set(cells + ends) & stairs_cols): break
            else: return None
            stairs_cols |= set(cells + ends)
            for i, (y, x) in enumerate(cells):
                z = a + i; g[z, y, x] = STAIR; g[z + 1:min(D, z + 4), y, x] = AIR
            ly, lx = ends[0]; g[a:a + 3, ly, lx] = AIR; ly, lx = ends[1]; g[b:b + 3, ly, lx] = AIR
    if nt == 2:                                                            # bridge corridor on a floor both towers have
        top2 = max(f for f in floors if (g[f, towers[1][0]:towers[1][0] + towers[1][2], towers[1][1]:towers[1][1] + towers[1][3]] == AIR).any())
        f = int(rng.choice([x for x in floors if x <= top2]))
        (ay, ax, ah, aw), (by, bx, bh, bw) = towers; ya, xa, yb, xb = ay + ah // 2, ax + aw // 2, by + bh // 2, bx + bw // 2
        y0, y1 = sorted((ya, yb)); x0, x1 = sorted((xa, xb))
        for y, x in [(ya, x) for x in range(x0, x1 + 1)] + [(y, xb) for y in range(y0, y1 + 1)]:
            if (y, x) not in stairs_cols: g[f:f + 2, y, x] = AIR
    ry, rx, h, w = towers[0]; m0 = np.zeros((D, D), bool); m0[ry:ry + h, rx:rx + w] = True
    allc = _walk_cells(g); first = [c for c in allc if c[0] == floors[0] and m0[c[1], c[2]]]
    top = max(c[0] for c in allc); last = [c for c in allc if c[0] == top]
    return g, first, last, allc, F


STRUCT = {"caves": cave_structure, "towers": tower_structure}


def make_env(env, rng, D=32):
    st = STRUCT[env](rng, D)
    if st is None: return None
    g, first, last, allc, nf = st
    if not first or not last: return None
    lv = place_objects(rng, g, first, last, allc, nf, D)
    if lv is None: return None
    sp = set(lv["obj"].keys) | set(lv["obj"].doors); wp = set(waypoints(lv["walk"]))   # the route as the format writes it
    return lv if sum(1 for c in lv["walk"] if tuple(c) in wp or tuple(c) in sp) <= NW else None


def sample_env(env, n, seed, D=32):
    rng = np.random.default_rng(seed); out = []
    while len(out) < n:
        lv = make_env(env, rng, D)
        if lv is not None: out.append(lv)
    return out
