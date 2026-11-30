"""E6 (variety and novelty over N) + metric sanity (spec 11.1-11.3), on the final levels saved by the E6 runs.
Per stage (before/after self-training) and N: variety (mean pairwise air Jaccard distance), unique-route rate, copy
check against all training levels (IoU >= 0.95 over shifts in [-2,2]^3), 1-NNA against real test levels, TPKL, feature
gap. Reference rows: real test levels (test-to-train IoU), and the sanity fixtures (all-rock, noise, smooth), which
must score worst on every quality metric.
python -u e6_variety.py            (stages before, after; or e.g. `e6_variety.py pca` for e6_bestofn_pca_s*)"""
import os, sys, glob, json
import numpy as np
from common import Run, ROOT
from ugen.novelty import variety, nearest_iou, one_nna, tpkl, fixtures
from ugen.metrics import level_stats, feature_gap
from ugen.evaluate import QKEYS

if __name__ == "__main__":
    stages = sys.argv[1:] or ["before", "after"]
    run = Run("e6_variety" + "".join(f"_{s}" for s in sys.argv[1:]), {})
    Gtr = np.load(os.path.join(ROOT, "data", "v2_train.npz"), allow_pickle=True)["G"]
    te = np.load(os.path.join(ROOT, "data", "v2_test.npz"), allow_pickle=True); Gte, Ste = te["G"][:300], te["S"][:300]
    real_stats = [level_stats(Gte[i], tuple(Ste[i])) for i in range(300)]
    rows = []

    def row(name, G, S=None, routes=None, copy=True):
        r = dict(name=name, n=len(G), variety=variety(G), one_nna=one_nna(Gte, G), tpkl=tpkl(Gte, G))
        st = [level_stats(G[i], tuple(S[i]) if S is not None else (1, 16, 16)) for i in range(len(G))]
        r["feature_gap"] = float(feature_gap(real_stats, st, QKEYS)["mean"])
        if routes is not None: r["unique_routes"] = len({tuple(map(tuple, w)) for w in routes}) / len(routes)
        if copy:
            iou = nearest_iou(G, Gtr); r.update(copy_rate=float((iou >= 0.95).mean()), nn_iou_median=float(np.median(iou)), nn_iou_p95=float(np.percentile(iou, 95)))
        rows.append(r); run.metrics["rows"] = rows; run.save()
        run.log(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}))

    te2 = np.load(os.path.join(ROOT, "data", "v2_test.npz"), allow_pickle=True)
    row("real_test_heldout", te2["G"][300:600], te2["S"][300:600])          # a second real set: the reference for every metric
    for name, G in fixtures(300).items(): row(f"fixture_{name}", G, copy=name != "all_rock")
    for stage in stages:
        files = [sorted(glob.glob(os.path.join(ROOT, "results", f"e6_bestofn_{stage}_s{s}", "*", "levels_*.npz")))[-1] for s in (0, 1, 2)]
        data = [np.load(f, allow_pickle=True) for f in files]
        for n in (1, 4, 16, 64):
            G = np.concatenate([d[f"model_N{n}"] for d in data]); S = np.concatenate([d[f"S_model_N{n}"] for d in data])
            W = [w for d in data for w in d[f"W_model_N{n}"]]
            row(f"{stage}_model_N{n}", G, S, W)
        G = np.concatenate([d["null_N16"] for d in data]); S = np.concatenate([d["S_null_N16"] for d in data])
        row(f"{stage}_null_N16", G, S, copy=False)
    sanity = {}
    for metric, worse in (("one_nna", "higher"), ("tpkl", "higher"), ("feature_gap", "higher")):
        vals = {r["name"]: r[metric] for r in rows}
        rock = vals["fixture_all_rock"]; others = [v for k, v in vals.items() if k != "fixture_all_rock"]
        sanity[metric] = bool(rock >= max(others)) if worse == "higher" else bool(rock <= min(others))
    run.metrics["sanity_all_rock_worst"] = sanity; run.save(); run.log("sanity (all-rock worst):", sanity); run.log("done", run.dir)
