"""A district is 1, 2 or 4 chunks on each axis. Coordinates are (z,y,x), as in checker.py.
Plan the shared edges once, carve across both halves, then search the assembled grid with keys.
The next district starts on the same storey as this one's exit. No vertical teleports.
"""
from dataclasses import dataclass
from itertools import product
import numpy as np
from scipy import ndimage
from . import checker
from .objects import Objects, reachable, shortest_path, shortest_path_with_solid
from .voxels import AIR, SOLID, STAIR


ENVIRONMENTS = ('keep', 'cave', 'tower', 'forge', 'crypt', 'reef')
SHAPES = ('square', 'wide', 'long')


@dataclass(frozen=True)
class Design:
    seed: int = 0
    size: int = 64
    environment: str = 'keep'
    shape: str = 'square'
    room: int = 5
    openness: int = 5
    symmetry: int = 5
    rise: int = 3
    branches: int = 5
    winding: int = 3
    hazards: int = 2
    locks: int = 1
    source: str = 'tt'

    def __post_init__(self):
        if self.size not in (32, 64, 128) or self.environment not in ENVIRONMENTS:
            raise ValueError('Unknown size or environment')
        if self.shape not in SHAPES: raise ValueError('Unknown room shape')
        if self.source not in ('rules', 'tt') or not 0 <= self.seed < 2**32:
            raise ValueError('Invalid source or seed')
        if not 0 <= self.locks <= 2 or not 0 <= self.rise <= 6 or not 0 <= self.hazards <= 4:
            raise ValueError('Expected 0-2 locks, 0-6 rise, 0-4 hazards')
        if not all(0 <= v <= 10 for v in (self.room, self.openness, self.symmetry, self.branches, self.winding)):
            raise ValueError('Room and passage parameters must be between 0 and 10')


def profile(d, rng, draft=None):
    """Procedural reference for the room model. Draft is a top-down projection."""
    y, x = np.mgrid[-16:16, -16:16]
    r = 4 + 0.45 * d.room
    a = abs(x); b = abs(y)
    if d.environment == 'cave':
        noise = ndimage.gaussian_filter(rng.normal(size=x.shape), 1.7)
        mask = np.hypot(a, b) < r + 8 * noise
        height = 6 + np.round(9 * noise).astype(int).clip(-2, 3)
    elif d.environment == 'tower':
        mask = (a + b < 1.45 * r) & (np.maximum(a, b) <= r)
        height = np.where(np.maximum(a, b) < r * .68, 15, 8)
    elif d.environment == 'forge':
        mask = (np.minimum(a, b) <= r * .55) & (np.maximum(a, b) <= r+2)
        height = np.where(a+b < r, 12, 5)
    elif d.environment == 'crypt':
        mask = (b <= r) & ((a <= r*.55) | ((b % 4 < 2) & (a < r+2)))
        height = np.where(a <= 2, 7, 4)
    elif d.environment == 'reef':
        mask = (np.hypot(x, y) <= r) | (np.hypot(a-5, b-4) < r*.6)
        height = np.rint(10 + 3*np.cos(.65*x)*np.cos(.65*y)).astype(int)
    else:
        mask = (a <= r) & (b <= r - rng.integers(0, 3))
        height = np.where((a <= 2) | (b <= 2), 8, 5)
    # Add side aisles or projected open columns. A fixed centre leaves space for items and junctions.
    if draft is not None:
        mask |= draft
    # Vaulted approaches, side chapels and clerestories above the lock axis.
    mask |= (a <= 1 + d.openness // 3) & (b <= r + 1)
    mask |= (abs(y - d.winding//2) <= 1) & (a <= r + 1)
    height += (d.rise//2) * (b <= 2) + d.locks * (a <= 1)
    height += (a + b <= 4) * d.hazards
    for _ in range(1 + d.branches//2):
        cy, cx = rng.integers(-6, 7, 2)
        mask |= (abs(y - cy) <= r * .52) & (abs(x - cx) <= r * .52)
    if d.shape == 'wide': mask = ndimage.binary_dilation(mask, np.ones((1, 7))) & (b <= 5)
    if d.shape == 'long': mask = ndimage.binary_dilation(mask, np.ones((7, 1))) & (a <= 5)
    mask &= (a <= 10) & (b <= 10)
    mirror = rng.random(mask.shape) < d.symmetry / 10
    other = (-np.arange(32)) % 32
    right = (x > 0) & mirror
    mask[right] = mask[:, other][right]
    height[right] = height[:, other][right]
    return mask, height


def chamber(g, d, rng, plan):
    if plan is None:
        mask, height = profile(d, rng)
    else:
        mask, height = np.zeros((32,32), bool), np.zeros((32,32), int)
        mask[6:27,6:27] = plan > 0
        height[6:27,6:27] = plan
        if d.symmetry == 10:
            mask[:,17:27] = mask[:,15:5:-1]
            height[:,17:27] = height[:,15:5:-1]
    y, x = np.mgrid[-16:16, -16:16]
    a, b = abs(x), abs(y)
    mask |= (a <= 3) & (b <= 3)
    height = height.clip(4, 23)
    # The NW corner is the stairwell. Reserve both corners for symmetrical plans.
    mask &= ~((y < -3) & (a > 3))
    labels, _ = ndimage.label(mask)
    mask = labels == labels[16, 16]
    for j in range(1, int(height.max()) + 1):
        g[4 + j][mask & (height >= j)] = AIR
    if d.environment != 'cave':
        for dy, dx in product((-3, 3), repeat=2):
            g[:, 16 + dy, 16 + dx] = SOLID


def passage(g, z, y, x, d, rng):
    """Two neighbouring hubs share a 32-step corridor. Transpose x/y for the other direction."""
    w = d.openness // 4
    bend = int(rng.choice([-1, 1])) * (d.winding // 2)
    # Keep bends out of the stair shaft (indices 3..11) and treasure alcove (24..25).
    bend = max(w - 4, bend)
    for i in range(33):
        t = min(i, 32 - i)
        h = min(d.rise, max(0, t - 10))
        offset = bend if t >= 12 else 0
        lo, hi = (min(0, bend), max(0, bend)) if t == 12 else (offset, offset)
        ys = slice(y + lo - w, y + hi + w + 1)
        # No old floor at the bottom of a slope; a three-cell passage also accommodates descending.
        g[z:z + h, ys, x+i] = STAIR
        g[z+h:z+h+4, ys, x+i] = AIR


def spiral(g, z, y, x):
    # 8 steps per side. The 33rd position is the next landing directly above the first.
    for i in range(33):
        t = i % 8
        dy, dx = ((11, 11-t), (11-t, 3), (3, 3+t), (3+t, 11))[(i // 8) % 4]
        g[z+i-1, y+dy, x+dx] = STAIR
        g[z+i:z+i+4, y+dy, x+dx] = AIR


def links(n, d, k):
    """One connected backbone per floor, plus loops controlled by the branch slider.
    Each edge is a single passage shared by its two rooms. Keep all shafts for alternate walks.
    """
    rng = np.random.default_rng([d.seed, k, 32])
    for a in range(n):
        edges = [(b,c,dy,dx) for b,c in product(range(n), repeat=2)
                 for dy,dx in ((1,0),(0,1)) if b+dy < n and c+dx < n]
        rng.shuffle(edges)
        groups = np.arange(n*n).reshape(n,n)
        for b,c,dy,dx in edges:
            u, v = groups[b,c], groups[b+dy,c+dx]
            if u == v and rng.integers(10) >= d.branches: continue
            groups[groups == v] = u
            yield a,b,c,dy,dx


def assemble(d, k, plans=None):
    if not 0 <= k < 2**31: raise ValueError('Invalid district index')
    D = d.size; n = D // 32
    if d.source == 'tt' and (plans is None or plans.shape != (n**3, 21, 21)):
        raise ValueError('Need one predicted room profile per chunk')
    if d.source == 'rules' and plans is not None: raise ValueError('Unexpected learned profiles')
    rng = np.random.default_rng([d.seed, k])
    g = np.full((D, D, D), SOLID, np.int8)
    cells = list(product(range(n), repeat=3))
    z0, z1 = (5, D-27) if k % 2 == 0 else (D-27, 5)
    start, goal = (z0, 16, 0), (z1, 16, D-1)
    keys = [(z0, D-16, 16), (z1, D-16, D-16)] if n > 1 else [(5, 14, 16), (5, 18, 16)]
    obj = Objects(keys=keys[:d.locks], doors=[(z1, 16, D-6), (z1, 16, D-3)][:d.locks])
    for j, (a, b, c) in enumerate(cells):
        z, y, x = 32*a, 32*b, 32*c
        chamber(g[z:z+32, y:y+32, x:x+32], d, rng, plans[j] if plans is not None else None)
        # Side branches extend beyond the room, away from the shared passages.
        if d.branches >= 2:
            r = 1 + d.branches // 4
            g[z+5:z+9, y+18:y+20, x+4:x+16] = AIR
            g[z+5:z+10, y+19:y+21+r, x+4:x+5+r] = AIR
            if d.branches >= 6:
                g[z+5:z+9, y+16:y+24, x+6:x+8] = AIR
                g[z+5:z+9, y+23:y+25, x+6:x+17] = AIR
                g[z+5:z+9, y+16:y+24, x+15:x+17] = AIR
        # An optional side gallery climbs to a treasure alcove.
        if j == 0 or rng.integers(10) < d.branches:
            g[z+5:z+9, y+16, x+16:x+26] = AIR
            for i in range(11):
                h = min(d.rise, max(0, i-3))
                g[z+5:z+5+h, y+16+i, x+24:x+26] = STAIR
                g[z+5+h:z+9+h, y+16+i, x+24:x+26] = AIR
            h = z+5+d.rise
            g[h:h+4, y+26:y+30, x+24:x+26] = AIR
            obj.chests.append((h, y+28, x+25))
        if d.hazards:
            for i, (dy, dx) in enumerate(((2,-2), (-2,2), (2,2), (-2,-2))[:d.hazards]):
                obj.hazards.append((z+5, y+16+dy, x+16+dx, 1, (j+i) % 2))
    # Leave the central axes and stairwell clear of each other's turns.
    for a,b,c,dy,dx in links(n, d, k):
        z, y, x = 32*a+5, 32*b+16, 32*c+16
        if dx: passage(g, z, y, x, d, rng)
        if dy: passage(g.swapaxes(1, 2), z, x, y, d, rng)
    for a, b, c in cells:
        z, y, x = 32*a+5, 32*b, 32*c
        if n > 1:
            g[z:z+4, y+11:y+17, x+11] = AIR
            g[z:z+4, y+16, x+11:x+17] = AIR
            if a+1 < n: spiral(g, z, y, x)
    # Two ways around a central pier. The fork lies entirely inside the first chunk.
    g[z0:z0+4, 16, :4] = AIR
    g[z0:z0+4, 13:20, 3] = AIR
    g[z0:z0+4, 13:20, 12] = AIR
    g[z0:z0+4, 16, 12:17] = AIR
    # Bends run south of the entrance. Keep a one-cell throat at x=5 for the two independent searches.
    w = d.openness // 4
    y = 19 + d.winding // 2
    g[z0:z0+4, 13-w:14, 3:13] = AIR
    g[z0:z0+4, 19:y+1, 3:5] = AIR
    g[z0:z0+4, 19:y+1, 10:13] = AIR
    g[z0:z0+4, y:y+1+w, 3:13] = AIR
    g[z0:z0+4, 10:27, 5] = SOLID
    g[z0:z0+4, 13, 5] = AIR
    g[z0:z0+4, y, 5] = AIR
    g[z0:z0+4, 14:19, 4:9] = SOLID
    # Seal the entire exit wall, including the sides of the gate. A key cannot be skipped via another tier.
    g[z1:z1+16, 5:28, D-6:] = SOLID
    g[z1:z1+4, 16, D-16:] = AIR
    return g, obj, start, goal


def verify(grid, obj, start, goal):
    """Return two actual exit walks around opposite sides of the pier, verified against the unchanged world."""
    D = grid.shape[0]
    floors = reachable(grid, obj, start)
    if any((z+5,y+16,x+16) not in floors for z,y,x in product(range(0,D,32), repeat=3)):
        raise ValueError('Disconnected room')
    for z,y,x in obj.chests:
        if (grid[z-1,y,x] == AIR or grid[z,y,x] != AIR or
                not any((z,y+dy,x+dx) in floors for dy,dx in ((1,0),(-1,0),(0,1),(0,-1)))):
            raise ValueError('Unreachable chest')
    walks = []
    for y in (13, slice(19, 27)):
        closed = grid.copy()
        closed[start[0]:start[0]+4, y, 5] = SOLID
        # For the second walk exclude the first walk's stairwells at every layer boundary.
        # Blocking a foot position with an object cannot create a new support surface.
        search = obj.copy()
        if walks: search.chests.extend(p for p in walks[0] if p[0] % 32 == 0)
        walk = shortest_path(closed, search, start, goal)
        ok, reason = checker.replay(grid, start, goal, walk, obj.keys, obj.doors, obj.chests, obj.hazard_cells())
        if not ok: raise ValueError(f'Bad district route: {reason}')
        walks.append(walk)
    if walks[0] == walks[1]: raise ValueError('Entrance fork collapsed')
    for i in range(len(obj.doors)):
        if shortest_path_with_solid(grid, obj, start, goal, i): raise ValueError('Bypass around district gate')
    return walks
