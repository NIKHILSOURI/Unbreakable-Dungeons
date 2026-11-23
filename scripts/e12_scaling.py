"""E12: resolution scaling of the shared TT basis against dense PCA (v2 structure rules at D = 16, 32, 64, 128).
Per D: n_train levels from the scaled generator (fixed seeds), n_test held-out levels. TT: streaming GPU fit (ranks
min(8^k, R) along the spatial sites, M code columns), encode/decode contracted core by core (no dense basis). PCA:
uncentred, Gram matrix accumulated block by block, basis columns accumulated block by block (out of core); if the dense
basis does not fit on the GPU the row is recorded with the measured requirement. Metrics on the test levels:
numbers stored, fit seconds, peak GPU MB, open-space IoU, lock share with the level's own route (lock only).
python -u e12_scaling.py [n_train] [n_test] [D list, e.g. 16,32,64,128]"""
import sys, os, time, json
import numpy as np, torch
from common import Run
from ugen.qtt import TTBasis, to_qtt_t, from_logits_t, tt_encode, tt_decode_logits, bits
from ugen.voxels import K
from ugen.generator_scaled import sample_scaled
from ugen.route import rebuild, lock

dev = "cuda"


def batches(G, D):
    b = max(2, int(400 * (32 / D) ** 3)); return lambda: (G[i:i + b] for i in range(0, len(G), b))


def iou(a, b):
    A, B = a == 0, b == 0; return float((A & B).sum() / max(1, (A | B).sum()))


def lock_share(raw, wps, D):
    path, _ = rebuild(wps, D); g = lock(raw, path); return float((g != raw).sum() / max(1, (g == 0).sum()))


def evaluate(decode_fn, Gt, W, D):
    R = []
    for i in range(0, len(Gt), max(1, int(64 * (32 / D) ** 3))):
        R.append(decode_fn(Gt[i:i + max(1, int(64 * (32 / D) ** 3))]))
    R = np.concatenate(R)
    return dict(iou=float(np.mean([iou(R[j], Gt[j]) for j in range(len(Gt))])),
                lock_share=float(np.mean([lock_share(R[j], W[j], D) for j in range(len(Gt))])))


def pca_fit(G, D, m, blk):
    """Out-of-core uncentred PCA: Gram (n x n) by blocks, then basis columns L = X^T U / sqrt(w) by blocks."""
    n = len(G); Gm = torch.zeros(n, n, dtype=torch.float64, device=dev)
    for i in range(0, n, blk):
        Xi = to_qtt_t(torch.as_tensor(G[i:i + blk], device=dev))
        for j in range(i, n, blk):
            Xj = Xi if j == i else to_qtt_t(torch.as_tensor(G[j:j + blk], device=dev))
            g = (Xi @ Xj.T).double(); Gm[i:i + len(Xi), j:j + len(Xj)] = g; Gm[j:j + len(Xj), i:i + len(Xi)] = g.T
            del Xj
        del Xi
    m = min(m, n); w, U = torch.linalg.eigh(Gm); w, U = w.flip(0)[:m], U.flip(1)[:, :m]; NV = D ** 3 * K
    L = torch.zeros(NV, m, device=dev)                                    # the dense basis: may not fit
    for i in range(0, n, blk):
        Xi = to_qtt_t(torch.as_tensor(G[i:i + blk], device=dev)); L += (Xi.T @ U[i:i + len(Xi)].float()); del Xi
    L /= w.clamp_min(1e-12).sqrt().float()[None]
    return L


if __name__ == "__main__":
    n_train = int(sys.argv[1]) if len(sys.argv) > 1 else 2000; n_test = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    Ds = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [16, 32, 64, 128]
    run = Run("e12_scaling", dict(n_train=n_train, n_test=n_test, Ds=Ds)); rows = []

    def log_row(r):
        rows.append(r); run.metrics["rows"] = rows; run.save()
        run.log(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}))

    for D in Ds:
        t0 = time.time()
        tr = sample_scaled(n_train, 1000 + D, D); te = sample_scaled(n_test, 2000 + D, D)
        G = np.stack([x["grid"] for x in tr]); Gt = np.stack([x["grid"] for x in te]); W = [x["wps"] for x in te]
        run.log(f"D={D}: generated {len(G)} + {len(Gt)} levels in {time.time() - t0:.0f}s, open fraction {float((G == 0).mean()):.4f}")
        B = bits(D)
        for R, M in ((64, 128), (256, 256), (512, 512)):
            if M > 3 * R: continue
            ranks = [min(8 ** (k + 1), R) for k in range(B)] + [M]
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
            try:
                b = TTBasis.fit(batches(G, D), D, ranks); fit_s = time.time() - t0; peak = torch.cuda.max_memory_allocated() / 2 ** 20
                dec = lambda g: from_logits_t(tt_decode_logits(b.cores, tt_encode(b.cores, to_qtt_t(torch.as_tensor(g, device=dev)))), D).cpu().numpy()
                log_row(dict(D=D, kind="TT", R=R, M=int(b.M), numbers=b.numbers(), fit_s=fit_s, peak_mb=peak, fits=True, **evaluate(dec, Gt, W, D)))
                del b
            except torch.cuda.OutOfMemoryError as e:
                log_row(dict(D=D, kind="TT", R=R, M=M, numbers=0, fit_s=time.time() - t0, peak_mb=torch.cuda.max_memory_allocated() / 2 ** 20, fits=False, msg=str(e)[:200]))
        for m in (16, 64, 128, 256):
            NV = D ** 3 * K; need_mb = NV * m * 4 / 2 ** 20
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
            try:
                L = pca_fit(G, D, m, max(2, int(200 * (32 / D) ** 3))); fit_s = time.time() - t0; peak = torch.cuda.max_memory_allocated() / 2 ** 20
                dec = lambda g: from_logits_t((to_qtt_t(torch.as_tensor(g, device=dev)) @ L) @ L.T, D).cpu().numpy()
                log_row(dict(D=D, kind="PCA", R=0, M=m, numbers=int(NV * m), fit_s=fit_s, peak_mb=peak, fits=True, **evaluate(dec, Gt, W, D)))
                del L
            except torch.cuda.OutOfMemoryError as e:
                log_row(dict(D=D, kind="PCA", R=0, M=m, numbers=int(NV * m), fit_s=time.time() - t0, peak_mb=torch.cuda.max_memory_allocated() / 2 ** 20,
                             fits=False, basis_mb_needed=need_mb, msg="does not fit in 6 GB GPU memory"))
        del G, Gt; torch.cuda.empty_cache()
    run.log("done", run.dir)
