"""Diagnose the connect best-of-16 gap from a dump (e3_v2 eval with dump: true): air-region sizes in model vs null raws,
and decoder variants (logit smoothing, fine-token truncation) applied identically to both, scored by the real guarantee.
python -u diag_decode.py <dump.pkl>"""
import sys, os, pickle
import numpy as np, torch, torch.nn.functional as F
from scipy import ndimage
from common import ROOT
from ugen.qtt import TTBasis, bits, order, K
from ugen import share_pool

S6 = ndimage.generate_binary_structure(3, 1); D = 32
CK = dict(specks=True, debris=True, prune=True, connect=True)


def logits(basis, codes):
    L = basis.L(); c = torch.as_tensor(codes, device=L.device)
    lg = c @ L[:, :c.shape[1]].T; B = bits(D); _, inv = order(D); n = lg.shape[0]
    return lg.reshape(n, *[2] * (3 * B), K).permute(0, *[int(i) + 1 for i in inv]).reshape(n, D, D, D, K)


def decode(basis, codes, blur=0.0, keep=None):
    c = codes.copy()
    if keep: c[:, keep:] = 0.0
    x = logits(basis, c)                                           # (n,D,D,D,K)
    if blur:
        y = x.permute(0, 4, 1, 2, 3)
        sm = F.avg_pool3d(y, 3, 1, 1, count_include_pad=False)
        x = ((1 - blur) * y + blur * sm).permute(0, 2, 3, 4, 1)
    return x.argmax(-1).to(torch.int8).cpu().numpy()


def regions(g):
    lab, k = ndimage.label(g == 0, S6); s = np.bincount(lab.ravel())[1:]
    return k, int((s < 8).sum()), int(s[s < 8].sum())


if __name__ == "__main__":
    Dm = pickle.load(open(sys.argv[1], "rb")); basis = TTBasis.load(os.path.join(ROOT, "data", "basis_v2_R512_M512.pt"))
    pool = share_pool.make_pool(12)
    for kind in ("model", "null"):
        R = np.array([regions(g) for d in Dm if d["kind"] == kind for g in d["raw"]])
        print(f"{kind}: regions {np.median(R[:, 0]):.0f}, specks (<8 cells) {np.median(R[:, 1]):.0f} holding {np.median(R[:, 2]):.0f} cells")
    # check: decoding the dumped codes reproduces the dumped raws
    d0 = Dm[0]; print("reproduces raw:", bool((decode(basis, d0["codes"]) == d0["raw"]).all()))
    variants = [("as is", {}), ("blur 0.5", dict(blur=0.5)), ("blur 1.0", dict(blur=1.0)),
                ("keep 384", dict(keep=384)), ("keep 256", dict(keep=256))]
    for name, kw in variants:
        out = {}
        for kind in ("model", "null"):
            L = [d for d in Dm if d["kind"] == kind]
            raws = [decode(basis, d["codes"], **kw) for d in L]
            tasks = [(g, d["wps"], d["T"], D, CK) for d, gs in zip(L, raws) for g in gs]
            res = pool.map(share_pool.full, tasks, chunksize=4)
            sh = np.array([r[2]["guarantee_share"] for r in res]).reshape(len(L), -1)
            ok = np.mean([r[2]["checker_ok"] for r in res])
            reg = np.median([regions(g)[0] for gs in raws for g in gs])
            out[kind] = (sh[:, 0], sh.min(1), ok, reg)
        (m1, m16, okm, rm), (n1, n16, okn, rn) = out["model"], out["null"]
        print(f"{name:9s} model N1 {m1.mean():.1%} N16 {m16.mean():.1%} (regions {rm:.0f}) | null N1 {n1.mean():.1%} N16 {n16.mean():.1%} "
              f"(regions {rn:.0f}) | N16 model better on {(m16 < n16).mean():.0%} | checker ok {okm:.3f}/{okn:.3f}", flush=True)
    pool.close(); pool.join()
