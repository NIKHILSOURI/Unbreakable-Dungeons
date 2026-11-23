"""Batched GPU flood fill. Must agree exactly with validator.py (test_gpu_validator_matches_cpu).
v1 rules (no objects). Key states, doors and hazards are added with generator v2."""
import torch
from .voxels import AIR


def _shift(x, dz, dy, dx):
    """out[:, z+dz, y+dy, x+dx] = x[:, z, y, x]; zero fill."""
    out = torch.zeros_like(x); n, D = x.shape[0], x.shape[1]
    def sl(d):
        return (slice(d, D), slice(0, D - d)) if d >= 0 else (slice(0, D + d), slice(-d, D))
    (tz, sz), (ty, sy), (tx, sx) = sl(dz), sl(dy), sl(dx)
    out[:, tz, ty, tx] = x[:, sz, sy, sx]; return out


def masks(G):
    """walk: walkable cells; head: AIR at z+2 (needed at the source before stepping up)."""
    air = G == AIR; n, D = G.shape[0], G.shape[1]
    walk = torch.zeros_like(air)
    walk[:, 1:D - 1] = air[:, 1:D - 1] & air[:, 2:D] & ~air[:, 0:D - 2]
    head = torch.zeros_like(air); head[:, :D - 2] = air[:, 2:]
    return walk, head


@torch.no_grad()
def flood(G, starts, max_iter=None, record_dist=False):
    """G: (n,D,D,D) int8 tensor; starts: (n,3) long. Returns reach mask (and first-reached step, -1 if never)."""
    n, D = G.shape[0], G.shape[1]; walk, head = masks(G)
    reach = torch.zeros_like(walk); idx = torch.arange(n, device=G.device)
    ok = walk[idx, starts[:, 0], starts[:, 1], starts[:, 2]]
    reach[idx, starts[:, 0], starts[:, 1], starts[:, 2]] = ok
    dist = None
    if record_dist:
        dist = torch.full(G.shape, -1, dtype=torch.int16, device=G.device); dist[reach] = 0
    max_iter = max_iter or D ** 3
    for it in range(1, max_iter + 1):
        new = torch.zeros_like(reach); rh = reach & head
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            new |= _shift(reach, 0, dy, dx)
            new |= _shift(rh, 1, dy, dx)
            new |= _shift(reach, -1, dy, dx)
        new &= walk; new &= ~reach
        if record_dist: dist[new] = it
        if not new.any(): break
        reach |= new
    return (reach, dist) if record_dist else reach


@torch.no_grad()
def playable(G, starts, goals):
    reach = flood(G, starts); idx = torch.arange(G.shape[0], device=G.device)
    return reach[idx, goals[:, 0], goals[:, 1], goals[:, 2]]
