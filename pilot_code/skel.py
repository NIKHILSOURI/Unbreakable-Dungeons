"""Skeleton tools: extract start->goal path, compress to waypoints, rebuild, lock into a grid."""
import os, numpy as np
os.environ["DSIZE"] = "32"
if __package__:
    from .common import *
else:  # Legacy pilot scripts execute from this directory.
    from common import *
from collections import deque

def shortest_path(g, s, t):
    if not (walkable(g, *s) and walkable(g, *t)): return None
    par, q = {s: None}, deque([s])
    while q:
        c = q.popleft()
        if c == t: break
        z, y, x = c
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if not (0 <= ny < D and 0 <= nx < D): continue
            for dz in (0, 1, -1):
                n = (z + dz, ny, nx)
                if n in par: continue
                if dz == 1 and (z + 2 >= D or g[z + 2, y, x] != AIR): continue
                if walkable(g, *n): par[n] = c; q.append(n)
    if t not in par: return None
    p = [t]
    while par[p[-1]] is not None: p.append(par[p[-1]])
    return p[::-1]

def waypoints(path):
    w = [path[0]]; step = lambda a, b: tuple(np.subtract(b, a))
    for i in range(1, len(path) - 1):
        if step(path[i - 1], path[i]) != step(path[i], path[i + 1]): w.append(path[i])
    w.append(path[-1]); return w

def rebuild(wps):
    """Connect waypoints with unit moves (x first, then y), climbing 1 per step on the first |dz| moves.
    If a leg is too short for its height change, a straight climb run is added first (x, then y if needed)."""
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
    """Force the path to be walkable: air + head room at each step, solid/stair below, head room before climbing."""
    g = g.copy()
    for i, (z, y, x) in enumerate(path):
        g[z, y, x] = AIR; g[z + 1, y, x] = AIR
        climb_in = i > 0 and path[i - 1][0] < z; climb_out = i + 1 < len(path) and path[i + 1][0] > z
        if g[z - 1, y, x] == AIR: g[z - 1, y, x] = STAIR if climb_in else SOLID
        if climb_out: g[z + 2, y, x] = AIR
    for i, (z, y, x) in enumerate(path):            # second pass: keep floors under path cells
        if g[z - 1, y, x] == AIR: g[z - 1, y, x] = SOLID
    return g

def overlaps(path):
    cols = {}
    for z, y, x in path: cols.setdefault((y, x), []).append(z)
    return any(abs(a - b) <= 3 for v in cols.values() for i, a in enumerate(v) for b in v[i + 1:])

def repair(g, s, t):
    """Safety net: carve a simple route s -> t (one straight staircase + flat walks) that never passes
    over itself, on top of the generated level. Tries climbing near the start and near the goal, 4 directions."""
    s = (int(np.clip(s[0], 1, D - 3)), s[1], s[2]); t = (int(np.clip(t[0], 1, D - 3)), t[1], t[2])
    h = abs(t[0] - s[0]); cands = [[s, t], [s, (s[0], t[1], s[2]), t], [s, (s[0], s[1], t[2]), t]]
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        a = (t[0], s[1] + dy * h, s[2] + dx * h); b = (s[0], t[1] - dy * h, t[2] - dx * h)
        cands += [[s, a, (t[0], a[1], t[2]), t], [s, a, (t[0], t[1], a[2]), t], [s, (s[0], b[1], s[2]), b, t], [s, (s[0], s[1], b[2]), b, t]]
    for w in cands:
        if any(not (0 <= p[1] < D and 0 <= p[2] < D) for p in w): continue
        p, _ = rebuild(w)
        if p[-1] != t or overlaps(p): continue
        g2 = lock(g, p)
        if playable(g2, s, t): return g2
    rng = np.random.default_rng(abs(hash((s, t))) % (2**32))       # last resort: seeded random detours
    for _ in range(500):
        k = int(rng.integers(1, 4)); zs = np.linspace(s[0], t[0], k + 2)[1:-1]
        w = [s] + [(int(round(z)), int(rng.integers(0, D)), int(rng.integers(0, D))) for z in zs] + [t]
        p, _ = rebuild(w)
        if p[-1] != t or overlaps(p): continue
        g2 = lock(g, p)
        if playable(g2, s, t): return g2
    return g

def separate(s, t):
    """Start and goal in the same column with 1 <= |dz| <= 3 conflict (one cell's floor is the
    other's head room). Nudge the goal one cube sideways. Returns (s, t, nudged)."""
    if s[1:] == t[1:] and 1 <= abs(s[0] - t[0]) <= 3:
        x = t[2] + 1 if t[2] + 1 < D else t[2] - 1
        return s, (t[0], t[1], x), True
    return s, t, False
