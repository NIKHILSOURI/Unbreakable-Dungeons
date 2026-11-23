"""Route tools, ported from pilot_code/skel.py: waypoints, rebuild, lock, overlaps (threshold 3), separate, repair."""
import numpy as np
from .voxels import AIR, SOLID, STAIR
from .validator import playable


def waypoints(path):
    w = [path[0]]
    for i in range(1, len(path) - 1):
        a = np.subtract(path[i], path[i - 1]); b = np.subtract(path[i + 1], path[i])
        if tuple(a) != tuple(b):
            w.append(path[i])
    w.append(path[-1]); return w


def rebuild(wps, D=32):
    """Waypoints -> unit-move path (x first, then y); climbs on the first |dz| moves; adds a straight climb run
    first if a leg is too short for its height change. Returns (path, exact)."""
    clamp = lambda p: (int(np.clip(p[0], 1, D - 3)), int(np.clip(p[1], 0, D - 1)), int(np.clip(p[2], 0, D - 1)))
    wps = [clamp(w) for w in wps]; path = [wps[0]]; exact = True
    for a, b in zip(wps[:-1], wps[1:]):
        z, y, x = path[-1]; dz = b[0] - z; n = abs(b[2] - x) + abs(b[1] - y)
        if (b[2] - x) and (b[1] - y): exact = False
        if n and abs(dz) not in (0, n): exact = False
        run, x2, y2 = [], x, y
        if abs(dz) > n:
            exact = False; found = False
            for extra in range(abs(dz) - n, 2 * D):
                for sx in (1, -1):
                    for sy in (1, -1):
                        for kx in range(extra, -1, -1):
                            ky = extra - kx; xa, ya = x + sx * kx, y + sy * ky
                            if not (0 <= xa < D and 0 <= ya < D): continue
                            if kx + ky + abs(b[2] - xa) + abs(b[1] - ya) >= abs(dz):
                                run, x2, y2, found = [(0, sx)] * kx + [(sy, 0)] * ky, xa, ya, True; break
                        if found: break
                    if found: break
                if found: break
        moves = run + [(0, int(np.sign(b[2] - x2)))] * abs(b[2] - x2) + [(int(np.sign(b[1] - y2)), 0)] * abs(b[1] - y2)
        for k, (dy, dx) in enumerate(moves):
            zs = int(np.sign(dz)) if k < abs(dz) else 0
            z, y, x = path[-1]; path.append((z + zs, y + dy, x + dx))
    return path, exact


def lock(g, path):
    """Carve the route: air + head room, head room before climbing, solid/stair support. Second pass keeps floors."""
    g = g.copy()
    for i, (z, y, x) in enumerate(path):
        g[z, y, x] = AIR; g[z + 1, y, x] = AIR
        climb_in = i > 0 and path[i - 1][0] < z; climb_out = i + 1 < len(path) and path[i + 1][0] > z
        if g[z - 1, y, x] == AIR: g[z - 1, y, x] = STAIR if climb_in else SOLID
        if climb_out: g[z + 2, y, x] = AIR
    for (z, y, x) in path:
        if g[z - 1, y, x] == AIR: g[z - 1, y, x] = SOLID
    return g


def tube(path):
    """Required class per cell for a route: {(z,y,x): class}. Same choices as lock()."""
    req = {}
    for i, (z, y, x) in enumerate(path):
        req[(z, y, x)] = AIR; req[(z + 1, y, x)] = AIR
        if i + 1 < len(path) and path[i + 1][0] > z: req[(z + 2, y, x)] = AIR
    for i, (z, y, x) in enumerate(path):
        if (z - 1, y, x) not in req:
            req[(z - 1, y, x)] = STAIR if (i > 0 and path[i - 1][0] < z) else SOLID
    return req


def overlaps(path):
    cols = {}
    for z, y, x in path: cols.setdefault((y, x), []).append(z)
    return any(abs(a - b) <= 3 for v in cols.values() for i, a in enumerate(v) for b in v[i + 1:])


def separate(s, t, D=32):
    """Start and goal in one column with 1 <= |dz| <= 3 conflict: nudge the goal one cube along x."""
    if tuple(s[1:]) == tuple(t[1:]) and 1 <= abs(s[0] - t[0]) <= 3:
        x = t[2] + 1 if t[2] + 1 < D else t[2] - 1
        return s, (t[0], t[1], x), True
    return s, t, False


def repair(g, s, t, D=32):
    """Carve a simple staircase route s -> t that never passes over itself, on top of g (the raw decoded level).
    Returns (grid, path) or (g, None) if every candidate failed (never seen in fuzzing)."""
    s = (int(np.clip(s[0], 1, D - 3)), int(s[1]), int(s[2])); t = (int(np.clip(t[0], 1, D - 3)), int(t[1]), int(t[2]))
    h = abs(t[0] - s[0]); cands = [[s, t], [s, (s[0], t[1], s[2]), t], [s, (s[0], s[1], t[2]), t]]
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        a = (t[0], s[1] + dy * h, s[2] + dx * h); b = (s[0], t[1] - dy * h, t[2] - dx * h)
        cands += [[s, a, (t[0], a[1], t[2]), t], [s, a, (t[0], t[1], a[2]), t],
                  [s, (s[0], b[1], s[2]), b, t], [s, (s[0], s[1], b[2]), b, t]]
    def attempt(w):
        if any(not (0 <= p[1] < D and 0 <= p[2] < D) for p in w): return None
        p, _ = rebuild(w, D)
        if p[-1] != t or overlaps(p): return None
        g2 = lock(g, p)
        return (g2, p) if playable(g2, s, t) else None
    for w in cands:
        r = attempt(w)
        if r: return r
    rng = np.random.default_rng(abs(hash((s, t))) % (2 ** 32))
    for _ in range(500):
        k = int(rng.integers(1, 4)); zs = np.linspace(s[0], t[0], k + 2)[1:-1]
        w = [s] + [(int(round(z)), int(rng.integers(0, D)), int(rng.integers(0, D))) for z in zs] + [t]
        r = attempt(w)
        if r: return r
    return g, None
