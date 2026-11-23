"""Generator v1: exact port of pilot_code/common.py (make_dungeon, sample). Same RNG calls, so the same seeds give
the same levels as the pilot. Generator v2 (floors, keys, doors, chests, hazards, long mode) is added below later."""
import numpy as np
from .voxels import AIR, SOLID, STAIR
from .validator import playable


def make_dungeon_v1(rng, D=32):
    S_ = D // 16; H = D // 2
    g = np.full((D, D, D), SOLID, np.int8)
    x0, y0 = int(rng.integers(3, 3 + 2 * S_)), int(rng.integers(2, D - 4))
    f1, f2 = 1, H + 1
    rooms = {f1: [(max(1, y0 - 1), max(1, x0 - 3), 4, 4)], f2: [(max(1, y0 - 1), x0 + H, 4, 4)]}
    for f in rooms:
        for _ in range(rng.integers(2 + S_ - 1, 4 + 2 * (S_ - 1))):
            h, w = rng.integers(3, 3 + 3 * S_), rng.integers(3, 3 + 3 * S_)
            rooms[f].append((int(rng.integers(1, D - h)), int(rng.integers(1, D - w)), int(h), int(w)))
    for f, rs in rooms.items():
        for (ry, rx, h, w) in rs:
            g[f:f + 3, ry:ry + h, rx:rx + w] = AIR
        cy = [r[0] + r[2] // 2 for r in rs]; cx = [r[1] + r[3] // 2 for r in rs]
        for i in range(1, len(rs)):
            ya, yb = sorted((cy[i - 1], cy[i])); xa, xb = sorted((cx[i - 1], cx[i]))
            g[f:f + 2, cy[i - 1], xa:xb + 1] = AIR
            g[f:f + 2, ya:yb + 1, cx[i]] = AIR
    for i in range(H):
        g[i + 1, y0:y0 + 2, x0 + i] = STAIR
        g[i + 2:min(D, i + 5), y0:y0 + 2, x0 + i] = AIR
    r1, r2 = rooms[f1][1], rooms[f2][1]
    return g, (f1, r1[0] + 1, r1[1] + 1), (f2, r2[0] + 1, r2[1] + 1)


def sample_v1(n, seed, D=32):
    """n playable v1 levels as (grid, start, goal); identical to pilot sample(n, seed)."""
    rng = np.random.default_rng(seed); out = []
    while len(out) < n:
        g, s, t = make_dungeon_v1(rng, D)
        if playable(g, s, t):
            out.append((g, s, t))
    return out
