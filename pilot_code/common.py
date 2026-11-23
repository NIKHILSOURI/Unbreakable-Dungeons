"""Shared code: 16^3 two-floor dungeon generator, validator, quantics reshape, TT-SVD."""
import numpy as np
from collections import deque

import os
D = int(os.environ.get("DSIZE", 16)); B = D.bit_length() - 1   # 32^3 -> 5 scale sites of dim 8
S_ = D // 16
AIR, SOLID, STAIR = 0, 1, 2
K = 3                             # voxel classes; start/goal are separate gameplay tokens
H = D // 2                        # slab height between floors

def make_dungeon(rng):
    g = np.full((D, D, D), SOLID, np.int8)                  # g[z, y, x]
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
    for i in range(H):                                     # staircase f1 -> f2
        g[i + 1, y0:y0 + 2, x0 + i] = STAIR
        g[i + 2:min(D, i + 5), y0:y0 + 2, x0 + i] = AIR
    r1, r2 = rooms[f1][1], rooms[f2][1]
    start = (f1, r1[0] + 1, r1[1] + 1)
    goal = (f2, r2[0] + 1, r2[1] + 1)
    return g, start, goal

def walkable(g, z, y, x):
    return 0 < z < D - 1 and g[z, y, x] == AIR and g[z + 1, y, x] == AIR and g[z - 1, y, x] != AIR

def playable(g, s, t):
    if not (walkable(g, *s) and walkable(g, *t)): return False
    seen, q = {s}, deque([s])
    while q:
        z, y, x = q.popleft()
        if (z, y, x) == t: return True
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if not (0 <= ny < D and 0 <= nx < D): continue
            for dz in (0, 1, -1):
                n = (z + dz, ny, nx)
                if n in seen: continue
                if dz == 1 and (z + 2 >= D or g[z + 2, y, x] != AIR): continue
                if walkable(g, *n): seen.add(n); q.append(n)
    return False

ORDER = [a * B + i for i in range(B) for a in range(3)] + [3 * B]
INV = np.argsort(ORDER)

def to_qtt(g):                     # (16,16,16) ints -> (8,8,8,8,K) one-hot, octree bit order
    oh = np.eye(K, dtype=np.float32)[g]
    return oh.reshape([2] * (3 * B) + [K]).transpose(ORDER).reshape([8] * B + [K])

def from_qtt(t):                   # (..., 8,8,8,8,K) -> (16,16,16,K)
    return t.reshape([2] * (3 * B) + [K]).transpose(INV).reshape(D, D, D, K)

def sample(n, seed):
    rng = np.random.default_rng(seed); out = []
    while len(out) < n:
        g, s, t = make_dungeon(rng)
        if playable(g, s, t): out.append((g, s, t))
    return out
