"""Guarantee pipeline for one generated level (v1 rules, no objects yet):
rebuild route -> separate -> decode -> (optional cleanup) -> lock -> validate -> repair if needed -> witness -> record."""
import time
import numpy as np
from .voxels import AIR
from .route import rebuild, separate, lock, repair, tube
from .validator import playable, shortest_path


def tube_arrays(path, device):
    import torch
    req = tube(path); zz, yy, xx, kk = zip(*[(z, y, x, k) for (z, y, x), k in req.items()])
    return [torch.tensor(a, device=device) for a in (zz, yy, xx, kk)]


def guarantee(raw, wps, D=32, cleanup_fn=None):
    """raw: decoded (D,D,D) int8 grid; wps: waypoints written by the model. Returns (final grid, record)."""
    t0 = time.perf_counter(); rec = {}
    path, exact = rebuild(wps, D); s, t = path[0], path[-1]; s, t, nudged = separate(s, t, D)
    rec.update(exact=bool(exact), nudged=bool(nudged), route_len=len(path))
    rec["playable_before"] = bool(playable(raw, s, t))
    base = raw
    if cleanup_fn is not None:
        base = cleanup_fn(raw, path); rec["cleanup_changed"] = int((base != raw).sum())
    fin = lock(base, path); ok = playable(fin, s, t); rep = False
    if not ok:
        fin2, rpath = repair(base, s, t, D); rep = True
        if rpath is not None: fin, path = fin2, rpath
        ok = playable(fin, s, t)
    witness = shortest_path(fin, s, t)
    nopen = max(1, int((fin == AIR).sum()))
    rec.update(repaired=rep, playable_final=bool(ok), start=tuple(map(int, s)), goal=tuple(map(int, t)),
               open_cells=nopen, guarantee_share=float((fin != raw).sum() / nopen),
               lock_changed=int((fin != base).sum()), witness_len=len(witness) if witness else 0,
               ms=1000 * (time.perf_counter() - t0))
    return fin, rec, witness
