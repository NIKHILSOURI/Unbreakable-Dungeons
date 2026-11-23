"""Playability-constrained decoding: project the QTT code onto {codes whose decoded path cells are walkable}.
Decoder is linear (logits = L @ c), so every path requirement is a linear inequality on c -> convex QP."""
import time, pickle, numpy as np
from scipy.optimize import nnls
from skel import *
d = pickle.load(open("stage1_32.pkl", "rb")); L, test = d["L"].astype(np.float64), d["test"]; shape = tuple([8] * B + [K])
IDX = from_qtt(np.arange(L.shape[0]).reshape(shape))            # (D,D,D,K) -> row of L
dec = lambda c: from_qtt((L @ c).reshape(shape)).argmax(-1).astype(np.int8)
MARGIN = 0.05
def requirements(path):
    req = {}
    for i, (z, y, x) in enumerate(path):
        req[(z, y, x)] = AIR; req[(z + 1, y, x)] = AIR
        if i + 1 < len(path) and path[i + 1][0] > z: req[(z + 2, y, x)] = AIR
    for i, (z, y, x) in enumerate(path):
        if (z - 1, y, x) not in req:
            req[(z - 1, y, x)] = STAIR if (i > 0 and path[i - 1][0] < z) else SOLID
    return req
def project(c, path):
    req = requirements(path); rows = []
    for (z, y, x), k in req.items():
        for j in range(K):
            if j != k: rows.append(L[IDX[z, y, x, k]] - L[IDX[z, y, x, j]])
    A = np.array(rows); h = A @ c - MARGIN                       # want A c' >= MARGIN
    if (h >= 0).all(): return c, 0
    # min ||c'-c||^2  s.t. A c' >= m   <=>  c' = c + A^T lam, lam >= 0 ;  dual as NNLS
    G = A @ A.T; v = A.T @ np.linalg.lstsq(G, h, rcond=None)[0]
    lam, _ = nnls(A.T, -v, maxiter=5000)
    return c + A.T @ lam, len(rows)
if __name__ == "__main__":
    tr = sample(3000, 21)
    Ctr = np.concatenate([np.stack([to_qtt(g) for g, _, _ in tr[i:i+500]]).reshape(-1, L.shape[0]) @ L for i in range(0, 3000, 500)])
    lo, hi = np.percentile(Ctr, 0.5, 0), np.percentile(Ctr, 99.5, 0)
    M = 128; out = {"lock": [], "proj": []}; t0 = time.time()
    for g, s, t in test[:150]:
        c = to_qtt(g).reshape(-1) @ L; q = np.clip(np.round((c - lo) / (hi - lo) * 15), 0, 15); c = lo + q / 15 * (hi - lo); c[M:] = 0
        raw = dec(c); path = rebuild(waypoints(shortest_path(g, s, t)))[0]
        a = lock(raw, path); cp, _ = project(c, path); b = dec(cp)
        for k, r in (("lock", a), ("proj", b)):
            A_, B_ = r == AIR, g == AIR
            out[k].append((playable(r, s, t), (r != raw).sum() / max(1, A_.sum()), (A_ & B_).sum() / (A_ | B_).sum(), (r == g).mean()))
    for k, v in out.items():
        v = np.array(v, float); print(f"{k:5s}: playable {v[:,0].mean():.1%} | changed {v[:,1].mean():.1%} of open cubes | open-space IoU with the real level {v[:,2].mean():.3f} | cubes right {v[:,3].mean():.4f}", flush=True)
    print(f"({time.time()-t0:.0f}s for 150 levels)")
