"""Generator v2 structure rules at any resolution D (E12): floors at the same relative heights (D = 64: z = 1, 22, 43;
two-floor levels use z = 1 and D/2 + 1), rooms 3 to max(4, 7D/32) wide (64^3: 3-14, 128^3: 3-28), rooms 3 high,
corridors 2 high, one straight 1-wide staircase between consecutive floors. Start on the first floor, goal on the last;
the route is the shortest walk. Objects are not needed for the scaling study."""
import numpy as np
from .voxels import AIR, SOLID, STAIR
from .validator import walkable, shortest_path
from .route import waypoints

DIRS = ((0, 1), (0, -1), (1, 0), (-1, 0))


def floors_for(D, F):
    if F == 2: return [1, D // 2 + 1]
    return [1, round(D * 22 / 64), round(D * 43 / 64)]


def _room_around(rng, y, x, D, rmax):
    h, w = int(rng.integers(3, rmax // 2 + 3)), int(rng.integers(3, rmax // 2 + 3))
    ry = int(np.clip(y - rng.integers(0, h), 1, D - 1 - h)); rx = int(np.clip(x - rng.integers(0, w), 1, D - 1 - w))
    return (ry, rx, h, w)


def structure(rng, D):
    rmax = max(4, 7 * D // 32); F = int(rng.choice([2, 3])); floors = floors_for(D, F)
    g = np.full((D, D, D), SOLID, np.int8); rooms = {f: [] for f in floors}; stairs = []; cols = set()
    for a, b in zip(floors[:-1], floors[1:]):
        h = b - a
        for _ in range(300):
            dy, dx = DIRS[int(rng.integers(4))]
            ys = int(rng.integers(2, D - 2)); xs = int(rng.integers(2, D - 2))
            cells = [(ys + i * dy, xs + i * dx) for i in range(h)]
            lo = (ys - dy, xs - dx); hi = (ys + h * dy, xs + h * dx)
            if all(2 <= p <= D - 3 for c in cells + [lo, hi] for p in c) and not (set(cells) & cols): break
        else:
            return None
        cols |= set(cells); stairs.append((a, cells))
        rooms[a].append(_room_around(rng, *lo, D, rmax)); rooms[b].insert(0, _room_around(rng, *hi, D, rmax))
    for f in floors:
        for _ in range(int(rng.integers(1, 5))):
            hh, ww = int(rng.integers(3, rmax + 1)), int(rng.integers(3, rmax + 1))
            rooms[f].append((int(rng.integers(1, D - hh)), int(rng.integers(1, D - ww)), hh, ww))
    for f, rs in rooms.items():
        for (ry, rx, hh, ww) in rs: g[f:f + 3, ry:ry + hh, rx:rx + ww] = AIR
        cy = [r[0] + r[2] // 2 for r in rs]; cx = [r[1] + r[3] // 2 for r in rs]
        for i in range(1, len(rs)):
            ya, yb = sorted((cy[i - 1], cy[i])); xa, xb = sorted((cx[i - 1], cx[i]))
            g[f:f + 2, cy[i - 1], xa:xb + 1] = AIR; g[f:f + 2, ya:yb + 1, cx[i]] = AIR
    for a, cells in stairs:
        for i, (y, x) in enumerate(cells):
            z = a + i; g[z, y, x] = STAIR; g[z + 1:min(D, z + 4), y, x] = AIR
    return g, floors, rooms


def sample_scaled(n, seed, D):
    """n playable levels: dict(grid, start, goal, wps)."""
    rng = np.random.default_rng(seed); out = []
    while len(out) < n:
        st = structure(rng, D)
        if st is None: continue
        g, floors, rooms = st
        def cells(f, rs):
            return [(f, y, x) for (ry, rx, hh, ww) in rs for y in range(ry, ry + hh) for x in range(rx, rx + ww) if walkable(g, f, y, x)]
        first, last = cells(floors[0], rooms[floors[0]]), cells(floors[-1], rooms[floors[-1]][1:] or rooms[floors[-1]])
        if not first or not last: continue
        s = first[int(rng.integers(len(first)))]; t = last[int(rng.integers(len(last)))]
        p = shortest_path(g, s, t)
        if p is None or len(p) < 8: continue
        out.append(dict(grid=g, start=s, goal=t, wps=[tuple(int(v) for v in c) for c in waypoints(p)]))
    return out
