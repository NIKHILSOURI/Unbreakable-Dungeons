"""Variety, novelty and distribution metrics on air masks (spec 11.2, 11.3), on the GPU.
- variety: mean pairwise Jaccard distance between air masks within a set (32^3).
- copy check: nearest training level by air-mask IoU maximised over shifts dz, dy, dx in [-2, 2]; the top `screen`
  candidates are found at 16^3 (2x mean pooling, threshold 0.5) and then scored exactly; copy if IoU >= 0.95.
- 1-NNA: leave-one-out 1-NN accuracy between a real and a generated set, Jaccard distance on 16^3 pooled air masks.
- TPKL: symmetric KL between the 2x2x2 structure-class pattern histograms (3^8 patterns, all-SOLID dropped, eps 1e-6)."""
import numpy as np, torch
import torch.nn.functional as F

SOLID = 1


def air(G, dev="cuda"):
    return (torch.as_tensor(np.asarray(G), device=dev) == 0).float()


def pool16(A):
    return (F.avg_pool3d(A[:, None], 2)[:, 0] >= 0.5).float()


def jaccard_matrix(A, B):
    """A (n,V), B (m,V) binary float -> (n,m) Jaccard distance."""
    inter = A @ B.T; ua = A.sum(1, keepdim=True); ub = B.sum(1, keepdim=True)
    union = ua + ub.T - inter
    return torch.where(union > 0, 1 - inter / union.clamp_min(1), torch.zeros_like(union))


def variety(G, dev="cuda"):
    A = air(G, dev).flatten(1); Dm = jaccard_matrix(A, A); n = len(A)
    return float(Dm.sum() / (n * (n - 1)))


def nearest_iou(G, Gtrain, screen=20, shift=2, dev="cuda", chunk=4096):
    """Max air IoU over training levels and integer shifts in [-shift, shift]^3, for each level in G."""
    A = air(G, dev); At = air(Gtrain, dev)
    P = pool16(A).flatten(1); Pt = pool16(At).flatten(1)
    best = []
    for i in range(len(A)):
        d = torch.cat([jaccard_matrix(P[i:i + 1], Pt[j:j + chunk])[0] for j in range(0, len(Pt), chunk)])
        cand = torch.topk(-d, screen).indices
        a = A[i]; m = 0.0
        pad = F.pad(At[cand], (shift,) * 6)                          # (k, D+2s, D+2s, D+2s)
        D = a.shape[0]
        for dz in range(2 * shift + 1):
            for dy in range(2 * shift + 1):
                for dx in range(2 * shift + 1):
                    b = pad[:, dz:dz + D, dy:dy + D, dx:dx + D]
                    inter = (b * a).flatten(1).sum(1); union = b.flatten(1).sum(1) + a.sum() - inter
                    m = max(m, float((inter / union.clamp_min(1)).max()))
        best.append(m)
    return np.array(best)


def one_nna(Greal, Ggen, dev="cuda"):
    A = pool16(air(Greal, dev)).flatten(1); B = pool16(air(Ggen, dev)).flatten(1)
    X = torch.cat([A, B]); lab = torch.cat([torch.zeros(len(A)), torch.ones(len(B))]).to(dev)
    Dm = jaccard_matrix(X, X); Dm.fill_diagonal_(float("inf"))
    nn = Dm.argmin(1); return float((lab[nn] == lab).float().mean())


def pattern_hist(G, dev="cuda"):
    X = torch.as_tensor(np.asarray(G), device=dev).long(); h = torch.zeros(3 ** 8, device=dev); D = X.shape[1]
    for j in range(0, len(X), 64):
        x = X[j:j + 64]; code = torch.zeros_like(x[:, :D - 1, :D - 1, :D - 1]); p = 1
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    code += x[:, dz:D - 1 + dz, dy:D - 1 + dy, dx:D - 1 + dx] * p; p *= 3
        h += torch.bincount(code.flatten(), minlength=3 ** 8).float()
    allsolid = sum(SOLID * 3 ** i for i in range(8)); h[allsolid] = 0
    return h


def tpkl(Greal, Ggen, dev="cuda", eps=1e-6):
    p = pattern_hist(Greal, dev); q = pattern_hist(Ggen, dev)
    if float(q.sum()) == 0 or float(p.sum()) == 0: return float("inf")       # e.g. all-rock: no non-rock pattern at all
    p = p / p.sum() + eps; q = q / q.sum() + eps; p, q = p / p.sum(), q / q.sum()
    return float(0.5 * ((p * (p / q).log()).sum() + (q * (q / p).log()).sum()))


def fixtures(n, D=32, seed=0):
    """Sanity fixtures: all-rock, noise (air with the real open fraction), smooth (blurred noise, thresholded)."""
    rng = np.random.default_rng(seed)
    rock = np.ones((n, D, D, D), np.int8)
    noise = np.where(rng.random((n, D, D, D)) < 0.03, 0, 1).astype(np.int8)
    from scipy import ndimage
    sm = np.stack([ndimage.gaussian_filter(rng.random((D, D, D)), 2.0) for _ in range(n)])
    thr = np.quantile(sm.reshape(n, -1), 0.97, axis=1)[:, None, None, None]
    smooth = np.where(sm > thr, 0, 1).astype(np.int8)
    return dict(all_rock=rock, noise=noise, smooth=smooth)
