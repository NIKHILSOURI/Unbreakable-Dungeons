"""Quality metrics on the open space only (all must rank the all-rock sanity level worst; see test_metric_sanity).

Level-level "junk" metrics used for the quality check:
- air_specks: share of air cells in air components smaller than 8 cells (bubbles in rock)
- floating_solid: share of non-air cells in solid components that do not touch the grid floor (z = 0) (debris)
- reach_frac: share of walkable cells reachable from the start (unusable open space lowers it)
- walk_frac: walkable cells / all cells; air_frac: air cells / all cells
- junctions, dead_ends: walkable cells with >= 3 / exactly 1 legal moves, per walkable cell"""
import numpy as np
from scipy import ndimage
from .voxels import AIR, SOLID
from .validator import walkable, neighbours, reachable_mask

S6 = ndimage.generate_binary_structure(3, 1)


def level_stats(g, s):
    D = g.shape[0]; air = g == AIR; n = g.size
    lab, k = ndimage.label(air, S6); sizes = np.bincount(lab.ravel())[1:] if k else np.zeros(0)
    air_specks = sizes[sizes < 8].sum() / max(1, air.sum())
    sol = ~air; slab, sk = ndimage.label(sol, S6)
    grounded = set(np.unique(slab[0][slab[0] > 0]))
    ssz = np.bincount(slab.ravel())
    floating = sum(ssz[i] for i in range(1, sk + 1) if i not in grounded) / max(1, sol.sum())
    walk = np.zeros(g.shape, bool)
    zs, ys, xs = np.nonzero(air)
    for z, y, x in zip(zs, ys, xs):
        if walkable(g, z, y, x): walk[z, y, x] = True
    nw = int(walk.sum()); reach = reachable_mask(g, s)
    deg = [sum(1 for _ in neighbours(g, c)) for c in zip(*np.nonzero(walk))]
    deg = np.array(deg) if deg else np.zeros(1)
    return dict(air_frac=air.mean(), walk_frac=nw / n, air_components=int(k), air_specks=float(air_specks),
                floating_solid=float(floating), reach_frac=float(reach.sum() / max(1, nw)),
                junctions=float((deg >= 3).mean()), dead_ends=float((deg == 1).mean()))


def jaccard_air(a, b):
    A, B = a == AIR, b == AIR; u = (A | B).sum()
    return 1.0 - ((A & B).sum() / u) if u else 0.0


def feature_gap(real_stats, gen_stats, keys):
    """Mean over features of Wasserstein-1(real, gen) / std(real)."""
    from scipy.stats import wasserstein_distance
    out = {}
    for k in keys:
        r = np.array([s[k] for s in real_stats]); q = np.array([s[k] for s in gen_stats])
        scale = max(r.std(), 0.05 * abs(r.mean()), 1e-3)     # floor: some real features have zero spread (e.g. 1 component)
        out[k] = wasserstein_distance(r, q) / scale
    out["mean"] = float(np.mean([out[k] for k in keys])); return out
