"""E2: rate-distortion of the shared tensor-train basis against dense PCA on v2 dungeons (procedural only).
For each seed, a fit set of n_fit training levels is resampled; TT (ranks R, M columns) and PCA (m columns) are fitted on
the same set. Quality on n_test test levels, unquantised round trip: open-space IoU, feature gap, round-trip playable,
lock share with the level's own route and objects (guarantee without cleanup), checker. Numbers stored = basis size.
python -u e2_rd.py ../configs/e2_rd.yaml"""
import sys, os, time, json
import numpy as np, torch, yaml
from common import Run, ROOT
from ugen.qtt import TTBasis, PCABasis
from ugen.route import waypoints
from ugen.metrics import level_stats, feature_gap
from ugen.evaluate import QKEYS
from ugen import share_pool

D = 32


def route_wps(walk, T):
    sp = {tuple(int(v) for v in T[j, 1:4]) for j in range(4) if T[j, 0] == 1}
    wp = set(waypoints(walk)); return [tuple(int(v) for v in c) for c in walk if tuple(c) in wp or tuple(c) in sp]


def iou(a, b):
    A, B = a == 0, b == 0; return float((A & B).sum() / max(1, (A | B).sum()))


if __name__ == "__main__":
    cfg = yaml.safe_load(open(sys.argv[1])); run = Run(cfg["exp"], cfg)
    DATA = cfg.get("data", "v2")                      # E17: e.g. dreamcubed_f0 (data/<data>_train.npz)
    tr = dict(np.load(os.path.join(ROOT, "data", f"{DATA}_train.npz"), allow_pickle=True)); Gtr = tr["G"]
    te = dict(np.load(os.path.join(ROOT, "data", f"{DATA}_test.npz"), allow_pickle=True))
    Gte, Ste, Ote, Wte = te["G"], te["S"], te["OBJ"], te["WALK"]
    nt = cfg["n_test"]; tests = list(range(nt))
    wps = [route_wps([tuple(int(v) for v in c) for c in Wte[i]], Ote[i]) for i in tests]
    pool = share_pool.make_pool(cfg.get("cpu_workers", 12))
    real = pool.map(share_pool.lock_stats, [(Gte[i], wps[i], Ote[i], D) for i in tests], chunksize=4)
    real_stats = [r[3] for r in real]
    run.log(f"real test levels: lock share {np.mean([r[0] for r in real]):.4f}, playable {np.mean([r[1] for r in real]):.3f}")
    rows = []

    def evaluate(kind, seed, basis, cols, extra):
        t0 = time.time(); Gt = Gte[tests]
        C = basis.encode(Gt)[:, :cols]; R = basis.decode(C)
        out = pool.map(share_pool.lock_stats, [(R[j], wps[j], Ote[i], D) for j, i in enumerate(tests)], chunksize=4)
        st = [o[3] for o in out]
        r = dict(kind=kind, seed=seed, cols=cols, numbers=int(extra["numbers"]), **{k: v for k, v in extra.items() if k != "numbers"},
                 iou=float(np.mean([iou(R[j], Gt[j]) for j in range(len(Gt))])),
                 feature_gap=float(feature_gap(real_stats, st, QKEYS)["mean"]),
                 playable=float(np.mean([o[1] for o in out])), lock_share=float(np.mean([o[0] for o in out])),
                 checker_ok=float(np.mean([o[2] for o in out])), eval_s=time.time() - t0)
        rows.append(r); run.metrics["rows"] = rows; run.save()
        run.log(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}))

    for seed in cfg["seeds"]:
        rng = np.random.default_rng(seed); fit = np.sort(rng.choice(len(Gtr), cfg["n_fit"], replace=False))
        Gf = Gtr[fit]; it = lambda: (Gf[i:i + 500] for i in range(0, len(Gf), 500))
        for R in cfg["tt_ranks"]:
            Mfit = max(cfg["tt_cols"]); t0 = time.time(); torch.cuda.reset_peak_memory_stats()
            b = TTBasis.fit(it, D, [8, min(64, R), min(512, R), R, R, Mfit]); fit_s = time.time() - t0
            peak = torch.cuda.max_memory_allocated() / 2 ** 20
            for M in cfg["tt_cols"]:
                if M > b.M: continue
                nums = sum(c.numel() for c in b.cores[:-1]) + b.cores[-1][:, :, :M].numel()
                evaluate("TT", seed, b, M, dict(numbers=nums, R=R, fit_s=fit_s, peak_mb=peak))
            del b; torch.cuda.empty_cache()
        t0 = time.time(); torch.cuda.reset_peak_memory_stats()
        p = PCABasis.fit(Gf, D, max(cfg["pca_cols"])); fit_s = time.time() - t0; peak = torch.cuda.max_memory_allocated() / 2 ** 20
        for m in cfg["pca_cols"]:
            evaluate("PCA", seed, p, m, dict(numbers=p.L().shape[0] * m, R=0, fit_s=fit_s, peak_mb=peak))
        del p; torch.cuda.empty_cache()
    pool.close(); pool.join(); run.log("done", run.dir)
