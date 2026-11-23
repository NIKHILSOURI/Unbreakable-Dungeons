"""CPU reference validator (exact pilot rules; objects are added in v2). Everything else must agree with it."""
from collections import deque
import numpy as np
from .voxels import AIR, HORIZ, DZ


def walkable(g, z, y, x):
    D = g.shape[0]
    return 0 < z < D - 1 and g[z, y, x] == AIR and g[z + 1, y, x] == AIR and g[z - 1, y, x] != AIR


def neighbours(g, c):
    """Legal moves from cell c (assumed walkable), in the fixed order."""
    D = g.shape[0]; z, y, x = c
    for dy, dx in HORIZ:
        ny, nx = y + dy, x + dx
        if not (0 <= ny < D and 0 <= nx < D):
            continue
        for dz in DZ:
            if dz == 1 and (z + 2 >= D or g[z + 2, y, x] != AIR):
                continue
            n = (z + dz, ny, nx)
            if 0 <= n[0] < D and walkable(g, *n):
                yield n


def shortest_path(g, s, t):
    """BFS parent chain from s to t (list of cells) or None. Deterministic."""
    s, t = tuple(map(int, s)), tuple(map(int, t))
    if not (walkable(g, *s) and walkable(g, *t)):
        return None
    par, q = {s: None}, deque([s])
    while q:
        c = q.popleft()
        if c == t:
            break
        for n in neighbours(g, c):
            if n not in par:
                par[n] = c; q.append(n)
    if t not in par:
        return None
    p = [t]
    while par[p[-1]] is not None:
        p.append(par[p[-1]])
    return p[::-1]


def playable(g, s, t):
    return shortest_path(g, s, t) is not None


def reachable_mask(g, s):
    """Bool mask of walkable cells reachable from s."""
    D = g.shape[0]; m = np.zeros(g.shape, bool); s = tuple(map(int, s))
    if not walkable(g, *s):
        return m
    m[s] = True; q = deque([s])
    while q:
        c = q.popleft()
        for n in neighbours(g, c):
            if not m[n]:
                m[n] = True; q.append(n)
    return m
