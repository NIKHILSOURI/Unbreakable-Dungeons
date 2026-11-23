"""E10: per-bond analysis of the shared tensor-train basis.
Site i holds bit i (MSB first) of z, y, x (one 2x2x2 zoom step); the last site is the structure class. Bond k joins
site k and k+1. (1) Spectra: the Gram eigenvalues at each site during the fit, normalised, and the entropy -sum p log p
across that bond, for dungeons, noise and smooth fixtures. (2) Truncation ablation: truncate one bond to rank r (others
full), re-encode and decode the test levels, and measure layout error (open space pooled to 4^3) and detail error
(tile-pattern KL, stair-cell F1). Prediction: early bonds hold layout, late bonds hold detail.
python -u e10_bonds.py [n_fit] [n_test]"""
import sys, os, json
import numpy as np, torch
import torch.nn.functional as F
from common import Run, ROOT
from ugen.qtt import TTBasis, PCABasis, to_qtt_t, bits
from ugen.voxels import K
from ugen.novelty import tpkl, fixtures

D = 32; RANKS = [8, 64, 512, 512, 512, 512]


def fit_with_spectra(levels_iter, ranks, device="cuda"):
    """TTBasis.fit, also returning the normalised eigenvalues at each site."""
    dims = [8] * bits(D) + [K]; cores, spectra = [], []
    for site, (d, rk) in enumerate(zip(dims, ranks)):
        r = 1 if site == 0 else cores[-1].shape[2]; G = None
        for Gb in levels_iter():
            X = to_qtt_t(torch.as_tensor(Gb, device=device)); cur = X.T.reshape(-1).reshape(dims[0], -1); rr = 1
            for c in cores:
                cur = cur.reshape(rr * c.shape[1], -1); cur = c.reshape(rr * c.shape[1], -1).T @ cur; rr = c.shape[2]
            cur = cur.reshape(r * d, -1); g = (cur @ cur.T).double(); G = g if G is None else G + g
        w, U = torch.linalg.eigh(G); w = w.flip(0).clamp_min(0); U = U.flip(1)[:, :min(rk, U.shape[0])].float().contiguous()
        cores.append(U.reshape(r, d, -1)); spectra.append((w / w.sum()).cpu().numpy())
    return TTBasis(cores, D), spectra


def truncate(b, bond, r):
    """Bond `bond` cut to rank r (others full). Cutting rows of the next core breaks orthonormality, so the dense basis
    is re-orthonormalised (QR): decoding is then the orthogonal projection onto the truncated space."""
    c = [x.clone() for x in b.cores]
    c[bond] = c[bond][:, :, :r].contiguous(); c[bond + 1] = c[bond + 1][:r].contiguous()
    L = TTBasis(c, D).L(); Q = torch.linalg.qr(L).Q.contiguous()
    return PCABasis(Q, D)


def pooled_air(G, dev="cuda"):
    A = (torch.as_tensor(np.asarray(G), device=dev) == 0).float()[:, None]
    return F.avg_pool3d(A, 8)[:, 0]                                    # (n,4,4,4) open fraction per 8^3 block


def stair_f1(R, G):
    a, b = R == 2, G == 2; tp = (a & b).sum(); return float(2 * tp / max(1, a.sum() + b.sum()))


def surface(G):
    """Open cells with at least one solid 6-neighbour (the wall/floor surface)."""
    A = np.asarray(G) == 0; S = np.zeros_like(A)
    for ax in (1, 2, 3):
        for sh in (1, -1):
            S |= A & ~np.roll(A, sh, axis=ax)
    return S


def surface_f1(R, G):
    a, b = surface(R), surface(G); tp = (a & b).sum(); return float(2 * tp / max(1, a.sum() + b.sum()))


if __name__ == "__main__":
    n_fit = int(sys.argv[1]) if len(sys.argv) > 1 else 4000; n_test = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    run = Run("e10_bonds", dict(n_fit=n_fit, n_test=n_test, ranks=RANKS))
    tr = np.load(os.path.join(ROOT, "data", "v2_train.npz"), allow_pickle=True); Gf = tr["G"][:n_fit]
    Gt = np.load(os.path.join(ROOT, "data", "v2_test.npz"), allow_pickle=True)["G"][:n_test]
    fx = fixtures(n_fit, D, seed=1)
    sets = dict(dungeons=Gf, noise=fx["noise"], smooth=fx["smooth"])
    spec = {}; basis = None
    for name, Gs in sets.items():
        b, sp = fit_with_spectra(lambda: (Gs[i:i + 500] for i in range(0, len(Gs), 500)), RANKS)
        ent = [float(-(p[p > 0] * np.log(p[p > 0])).sum()) for p in sp]
        top = [[float(x) for x in p[:64]] for p in sp]
        spec[name] = dict(entropy=ent, top64=top, rank_for_99=[int(np.searchsorted(np.cumsum(p), 0.99) + 1) for p in sp])
        run.log(name, "entropy per site", [round(e, 2) for e in ent], "rank for 99%", spec[name]["rank_for_99"])
        if name == "dungeons": basis = b
        else: del b
        torch.cuda.empty_cache()
    run.metrics["spectra"] = spec; run.save()
    Pt = pooled_air(Gt); full = basis.decode(basis.encode(Gt))
    base = dict(layout=float((pooled_air(full) - Pt).abs().mean()), tpkl=tpkl(Gt, full), stair_f1=stair_f1(full, Gt), surface_f1=surface_f1(full, Gt))
    run.log("full basis", json.dumps({k: round(v, 4) for k, v in base.items()})); rows = []
    for bond in range(len(RANKS) - 1):
        for r in (4, 16, 64):
            if r >= basis.cores[bond].shape[2]: continue
            tb = truncate(basis, bond, r); R = tb.decode(tb.encode(Gt))
            row = dict(bond=bond, rank=r, full_rank=int(basis.cores[bond].shape[2]),
                       layout=float((pooled_air(R) - Pt).abs().mean()), tpkl=tpkl(Gt, R), stair_f1=stair_f1(R, Gt), surface_f1=surface_f1(R, Gt))
            rows.append(row); run.log(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}))
            del tb; torch.cuda.empty_cache()
    run.metrics.update(full=base, truncation=rows); run.save(); run.log("done", run.dir)
