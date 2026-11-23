"""E7: guarantee fuzz. n random cases through guarantee_v2 (with and without the connect cleanup); every case must end
playable and accepted by the independent checker replay. Inputs mix: noise grids (open fraction 0.05-0.95, stairs 4%),
all-rock, all-air, smooth blobs and real test levels; random waypoint routes (2-8 cells, 1-31 high); random object tables
(0-2 key/door pairs, 0-3 chests, 0-4 hazards). Failures are saved for inspection.
python -u e7_fuzz.py [n] [workers]"""
import sys, os, json, time
import numpy as np
from multiprocessing import get_context
from common import Run, ROOT


def case(i):
    from scipy import ndimage
    from ugen.voxels import AIR, SOLID, STAIR
    from ugen.objects import Objects
    from ugen.guarantee_v2 import guarantee_v2, objects_to_table
    from ugen.cleanup import make_cleanup
    rng = np.random.default_rng(10_000_000 + i); kind = int(rng.integers(5))
    if kind == 0:
        p = rng.uniform(0.05, 0.95); g = np.where(rng.random((32, 32, 32)) < p, AIR, SOLID).astype(np.int8); g[rng.random(g.shape) < 0.04] = STAIR
    elif kind == 1: g = np.full((32, 32, 32), SOLID, np.int8)
    elif kind == 2: g = np.full((32, 32, 32), AIR, np.int8)
    elif kind == 3:
        sm = ndimage.gaussian_filter(rng.random((32, 32, 32)), 2.0); g = np.where(sm > np.quantile(sm, rng.uniform(0.6, 0.97)), AIR, SOLID).astype(np.int8)
    else:
        g = REAL[int(rng.integers(len(REAL)))].copy()
    cell = lambda: (int(rng.integers(1, 31)), int(rng.integers(0, 32)), int(rng.integers(0, 32)))
    wps = [cell() for _ in range(int(rng.integers(2, 9)))]
    o = Objects(keys=[cell() for _ in range(2)], doors=[cell() for _ in range(2)], chests=[cell() for _ in range(int(rng.integers(0, 4)))],
                hazards=[(*cell(), int(rng.choice([2, 4, 6, 8])), int(rng.integers(2))) for _ in range(int(rng.integers(0, 5)))])
    npairs = int(rng.integers(0, 3)); o.keys, o.doors = o.keys[:npairs], o.doors[:npairs]
    cf = make_cleanup(specks=True, debris=True, prune=True, connect=True) if rng.random() < 0.5 else None
    try:
        gg, ob, rec, walk = guarantee_v2(g, wps, objects_to_table(o), 32, cleanup_fn=cf)
        ok = bool(rec["playable_final"] and rec["checker_ok"])
        return dict(i=i, kind=kind, ok=ok, repaired=bool(rec["repaired"]), share=float(rec["guarantee_share"]),
                    ms=float(rec["ms"]), msg="" if ok else str(rec.get("checker_msg")), cleanup=cf is not None)
    except Exception as e:
        return dict(i=i, kind=kind, ok=False, repaired=False, share=float("nan"), ms=0.0, msg=f"exception: {e!r}", cleanup=cf is not None)


def init():
    global REAL
    REAL = np.load(os.path.join(ROOT, "data", "v2_test.npz"), allow_pickle=True)["G"][:200]


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100000; w = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    run = Run("e7_fuzz", dict(n=n, workers=w)); t0 = time.time(); res = []
    with get_context("spawn").Pool(w, initializer=init) as p:
        for k, r in enumerate(p.imap_unordered(case, range(n), chunksize=50)):
            res.append(r)
            if (k + 1) % 5000 == 0:
                bad = sum(not x["ok"] for x in res); run.log(f"{k + 1} cases, failures {bad}, {time.time() - t0:.0f}s")
    bad = [r for r in res if not r["ok"]]
    kinds = ["noise", "all_rock", "all_air", "smooth", "real"]
    by = {kinds[k]: dict(n=sum(r["kind"] == k for r in res), fail=sum(r["kind"] == k and not r["ok"] for r in res),
                         repaired=float(np.mean([r["repaired"] for r in res if r["kind"] == k])),
                         share=float(np.nanmean([r["share"] for r in res if r["kind"] == k]))) for k in range(5)}
    run.metrics.update(n=n, failures=len(bad), by_kind=by, fail_examples=bad[:50],
                       ms_median=float(np.median([r["ms"] for r in res])), ms_p95=float(np.percentile([r["ms"] for r in res], 95)))
    run.save(); run.log(f"done: {n} cases, {len(bad)} failures", json.dumps(by)); run.log("done", run.dir)
