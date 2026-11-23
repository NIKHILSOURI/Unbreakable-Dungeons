"""Gameplay objects (stored as tokens, never in the tensor train) and the object-aware validator (spec Section 2.3).

passable(cell, keys) = grid AIR and not a chest cell and (not a DOOR_i cell or keys has bit i)
walkable(z,y,x,keys) = 0<z<D-1, passable at z and z+1, support at z-1 is SOLID/STAIR, (z,y,x) not a hazard cell
moves: 4 horizontal x dz in {0,+1,-1}; dz=+1 also needs passable(z+2) at the source; entering KEY_i sets bit i.
With no objects this reduces exactly to validator.py."""
from collections import deque
from dataclasses import dataclass, field
import numpy as np
from .voxels import AIR, HORIZ, DZ

FIRE, POISON = 0, 1
SIZES = (2, 4, 6, 8)


@dataclass
class Objects:
    keys: list = field(default_factory=list)        # [(z,y,x)] for KEY1, KEY2 (index i -> bit i)
    doors: list = field(default_factory=list)       # [(z,y,x)] feet cell; occupies z and z+1
    chests: list = field(default_factory=list)      # [(z,y,x)]
    hazards: list = field(default_factory=list)     # [(z,y,x,size,type)] corner at feet level
    hazard_off: set = field(default_factory=set)    # zone cells switched off by the guarantee (route cells)

    def copy(self):
        return Objects(list(self.keys), list(self.doors), list(self.chests), list(self.hazards), set(self.hazard_off))

    def hazard_cells(self):
        out = set()
        for z, y, x, s, _ in self.hazards:
            for dy in range(s):
                for dx in range(s): out.add((z, y + dy, x + dx))
        return out - self.hazard_off

    def to_dict(self):
        return dict(keys=self.keys, doors=self.doors, chests=self.chests, hazards=self.hazards)


class World:
    """Pre-indexed grid + objects for fast BFS."""

    def __init__(self, g, obj=None, solid_doors=()):
        self.g = g; self.D = g.shape[0]; obj = obj or Objects(); self.obj = obj
        self.chest = set(map(tuple, obj.chests)); self.haz = obj.hazard_cells()
        self.door = {}                                   # cell -> door index (both z and z+1)
        self.solid = set()
        for i, (z, y, x) in enumerate(obj.doors):
            for c in ((z, y, x), (z + 1, y, x)):
                if i in solid_doors: self.solid.add(c)
                else: self.door[c] = i
        self.key = {tuple(k): i for i, k in enumerate(obj.keys)}
        # precomputed masks per key state (4 states): passable P[k], walkable Wk[k]
        D = self.D; air = g == AIR; base = air.copy()
        for c in self.chest | self.solid:
            if 0 <= c[0] < D: base[c] = False
        P = np.repeat(base[None], 4, 0)
        for c, i in self.door.items():
            if 0 <= c[0] < D:
                for k in range(4):
                    if not (k >> i) & 1: P[k][c] = False
        Wk = np.zeros_like(P); sup = ~air
        Wk[:, 1:D - 1] = P[:, 1:D - 1] & P[:, 2:D] & sup[None, 0:D - 2]
        for c in self.haz:
            if 0 <= c[0] < D and 0 <= c[1] < D and 0 <= c[2] < D: Wk[:, c[0], c[1], c[2]] = False
        self.P, self.Wk = P, Wk

    def passable(self, c, keys):
        z, y, x = c
        if not (0 <= z < self.D) or self.g[z, y, x] != AIR or c in self.chest or c in self.solid: return False
        i = self.door.get(c)
        return i is None or bool(keys >> i & 1)

    def walkable(self, c, keys):
        z, y, x = c
        return (0 < z < self.D - 1 and self.passable(c, keys) and self.passable((z + 1, y, x), keys)
                and self.g[z - 1, y, x] != AIR and c not in self.haz)

    def moves(self, state):
        z, y, x, k = state; D = self.D; Wk = self.Wk[k]
        head = z + 2 < D and self.P[k, z + 2, y, x]
        for dy, dx in HORIZ:
            ny, nx = y + dy, x + dx
            if not (0 <= ny < D and 0 <= nx < D): continue
            for dz in DZ:
                if dz == 1 and not head: continue
                nz = z + dz
                if 0 <= nz < D and Wk[nz, ny, nx]:
                    n = (nz, ny, nx)
                    yield n + (k | (1 << self.key[n]) if n in self.key else k,)

    def bfs(self, s, t=None):
        s = tuple(map(int, s)); k0 = (1 << self.key[s]) if s in self.key else 0
        if not self.walkable(s, k0): return None, None
        st = s + (k0,); par = {st: None}; q = deque([st]); hit = None
        while q:
            c = q.popleft()
            if t is not None and c[:3] == tuple(t): hit = c; break
            for n in self.moves(c):
                if n not in par: par[n] = c; q.append(n)
        return par, hit


def shortest_path(g, obj, s, t):
    """Witness walk (list of cells) from s to t with key state, or None. Deterministic."""
    w = World(g, obj); par, hit = w.bfs(s, t)
    if hit is None: return None
    p = [hit]
    while par[p[-1]] is not None: p.append(par[p[-1]])
    return [c[:3] for c in p[::-1]]


def playable(g, obj, s, t):
    return shortest_path(g, obj, s, t) is not None


def reachable(g, obj, s, solid_doors=()):
    """Set of cells reachable from s (any key state)."""
    w = World(g, obj, solid_doors); par, _ = w.bfs(s)
    return set() if par is None else {c[:3] for c in par}


def door_necessary(g, obj, s, t, i):
    """Playable, and not playable when DOOR_i is solid."""
    return playable(g, obj, s, t) and shortest_path_with_solid(g, obj, s, t, i) is None


def shortest_path_with_solid(g, obj, s, t, i):
    w = World(g, obj, solid_doors=(i,)); par, hit = w.bfs(s, t)
    return None if hit is None else hit


def keys_in_order(walk, obj):
    """The walk visits KEY_i before DOOR_i for every door."""
    pos = {c: n for n, c in enumerate(walk)} ; first = {}
    for n, c in enumerate(walk): first.setdefault(c, n)
    for i, d in enumerate(obj.doors):
        if i >= len(obj.keys): return False
        kd, dd = first.get(tuple(obj.keys[i])), first.get(tuple(d))
        if dd is None: continue
        if kd is None or kd > dd: return False
    return True
