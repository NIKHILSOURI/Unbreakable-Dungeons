"""Optional cleanup before the lock. Every cell it changes is counted in the guarantee share (it is part of the
guarantee, never hidden). Three rules, each switchable:
- specks: air components (6-connected) smaller than `min_air` cells that do not touch the route tube -> SOLID
- debris: non-air components that do not touch the bottom layer (z = 0) and are smaller than `max_debris` -> AIR
- prune: air components that do not touch the route tube (unreachable rooms) -> SOLID"""
import numpy as np
from scipy import ndimage
from .voxels import AIR, SOLID
from .route import tube

S6 = ndimage.generate_binary_structure(3, 1)


def _walk_mask(g):
    air = g == AIR; W = np.zeros_like(air)
    W[1:-1] = air[1:-1] & air[2:] & ~air[:-2]; return W


def connect_rooms(g, TA, path, min_cells=6):
    """For each open region not joined to the route: if it holds >= min_cells walkable cells, dig an L-shaped
    corridor (2 high, with a floor) on its floor level to the nearest route cell at that level; else leave it
    for the prune rule. Returns the new grid and the number of regions joined."""
    W = _walk_mask(g); lab, k = ndimage.label((g == AIR) | TA, S6)
    if k <= 1: return g, 0
    on = np.zeros(k + 1, bool); on[np.unique(lab[TA])] = True; on[0] = True
    route = np.array([c for c in path]); joined = 0; g = g.copy()
    for comp in np.nonzero(~on)[0]:
        cells = np.argwhere(W & (lab == comp))
        if len(cells) < min_cells: continue
        best = None
        for z in np.unique(cells[:, 0]):
            rc = route[route[:, 0] == z]
            if not len(rc): continue
            cc = cells[cells[:, 0] == z]
            dd = np.abs(cc[:, None, 1:] - rc[None, :, 1:]).sum(-1); i, j = np.unravel_index(dd.argmin(), dd.shape)
            if best is None or dd[i, j] < best[0]: best = (dd[i, j], cc[i], rc[j])
        if best is None or best[0] > 24: continue
        _, a, b = best; z = int(a[0]); y, x = int(a[1]), int(a[2])
        steps = [(y, xx) for xx in range(x, int(b[2]) + (1 if b[2] >= x else -1), 1 if b[2] >= x else -1)]
        steps += [(yy, int(b[2])) for yy in range(y, int(b[1]) + (1 if b[1] >= y else -1), 1 if b[1] >= y else -1)]
        for yy, xx in steps:
            g[z, yy, xx] = AIR; g[z + 1, yy, xx] = AIR
            if g[z - 1, yy, xx] == AIR: g[z - 1, yy, xx] = SOLID
        joined += 1
    return g, joined


def make_cleanup(specks=True, debris=True, prune=False, connect=False, min_air=8, max_debris=8):
    def clean(raw, path):
        g = raw.copy(); T = np.zeros(g.shape, bool); TA = np.zeros(g.shape, bool)
        for (z, y, x), k in tube(path).items():
            T[z, y, x] = True
            if k == AIR: TA[z, y, x] = True                 # cells the lock will open
        T_support = T & ~TA
        if debris:
            lab, k = ndimage.label(g != AIR, S6)
            if k:
                sizes = np.bincount(lab.ravel()); grounded = np.zeros(k + 1, bool); grounded[np.unique(lab[0])] = True
                bad = (~grounded) & (sizes < max_debris); bad[0] = False
                g[bad[lab] & ~T] = AIR
        if connect:
            g, _ = connect_rooms(g, TA, path)
        if specks or prune:
            lab, k = ndimage.label((g == AIR) | TA, S6)          # the route counts as open: it will be carved
            if k:
                sizes = np.bincount(lab.ravel()); on_tube = np.zeros(k + 1, bool); on_tube[np.unique(lab[TA])] = True
                bad = np.zeros(k + 1, bool)
                if specks: bad |= (sizes < min_air) & ~on_tube
                if prune: bad |= ~on_tube
                bad[0] = False
                g[bad[lab] & ~TA & (g == AIR)] = SOLID
        return g
    return clean
