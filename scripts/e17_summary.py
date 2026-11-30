"""E17 summary (Dream-Cubed, leave-one-map-out, 6 folds), on the latest e17_tt_f<k> and e17_pca_f<k> runs:
- per fold and pooled (6 x 100 routes): guarantee share model / null at N=1 and N=16 for TT and PCA, paired Wilcoxon;
- real held-out levels through the guarantee (connect, 100 per fold): share, checker ok; air and stair fractions;
- realism of the final levels at N=16 per fold: variety, 1-NNA and TPKL against 300 real held-out levels, copy rate
  against the fold's training levels; basis transfer (air IoU at 128 TT coefficients, dungeon basis vs own basis).
python -u e17_summary.py"""
import os, glob, json
import numpy as np
from scipy.stats import wilcoxon
from common import Run, ROOT
from ugen.qtt import TTBasis
from ugen.dreamcubed import MAPS
from ugen.novelty import variety, nearest_iou, one_nna, tpkl
from ugen.guarantee_v2 import guarantee_v2
from ugen.cleanup import make_cleanup
from e5_ladder import route_wps


def latest(exp):
    f = sorted(glob.glob(os.path.join(ROOT, "results", exp, "*", "metrics.json")))
    return os.path.dirname(f[-1]) if f else None


def p(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(wilcoxon(a, b).pvalue) if len(a) and np.any(a != b) else 1.0


if __name__ == "__main__":
    run = Run("e17_summary", dict(maps=MAPS)); cf = make_cleanup(specks=True, debris=True, prune=True, connect=True)
    tt_dun = TTBasis.load(os.path.join(ROOT, "data", "basis_v2_R512_M512.pt")); pooled = {}; out = {}
    for k, m in enumerate(MAPS):
        ld = lambda s: dict(np.load(os.path.join(ROOT, "data", f"dreamcubed_f{k}_{s}.npz"), allow_pickle=True))
        tr, te = ld("train"), ld("test"); Gte = te["G"]; r = dict(map=m, n_train=len(tr["G"]), n_test=len(Gte))
        r["air_frac"] = float((Gte == 0).mean()); r["stair_frac"] = float((Gte == 2).mean())
        sh = []
        for i in range(min(100, len(Gte))):
            w = route_wps([tuple(int(v) for v in c) for c in te["WALK"][i]], te["OBJ"][i])
            g, o, rec, walk = guarantee_v2(Gte[i], w, te["OBJ"][i], 32, cleanup_fn=cf); sh.append((rec["guarantee_share"], rec["checker_ok"]))
        r["real_share"] = float(np.mean([s for s, _ in sh])); r["real_checker_ok"] = float(np.mean([c for _, c in sh]))

        def iou(basis):
            C = basis.encode(Gte[:300]); C[:, 128:] = 0.0; R = basis.decode(C); A, B = R == 0, Gte[:300] == 0
            return float(np.mean((A & B).sum((1, 2, 3)) / np.maximum(1, (A | B).sum((1, 2, 3)))))
        r["iou128_dungeon_basis"] = iou(tt_dun)
        r["iou128_own_basis"] = iou(TTBasis.load(os.path.join(ROOT, "data", f"basis_dreamcubed_f{k}_R512_M512.pt")))
        for ver in ("tt", "pca"):
            d = latest(f"e17_{ver}_f{k}")
            if d is None: r[ver] = "missing"; continue
            met = json.load(open(os.path.join(d, "metrics.json"))); ev = met["seed0_connect_k128"]; pr = ev["per_route"]
            x = {f"{a}_N{n}": float(np.mean(pr[f"{a}_N{n}"])) for a in ("model", "null") for n in (1, 16)}
            x.update({f"p_N{n}": p(pr[f"model_N{n}"], pr[f"null_N{n}"]) for n in (1, 16)})
            x["checker_ok"] = ev.get("cascade", {}).get("model_N16", {}).get("checker_ok") if isinstance(ev.get("cascade", {}).get("model_N16"), dict) else None
            x["basis_numbers"] = met.get("basis_numbers"); x["peak_gpu_MB"] = met.get("peak_gpu_MB")
            for n in (1, 16):
                for a in ("model", "null"): pooled.setdefault((ver, a, n), []).extend(pr[f"{a}_N{n}"])
            lf = os.path.join(d, "levels_seed0_connect_k128.npz")
            if os.path.exists(lf):
                L = dict(np.load(lf, allow_pickle=True)); G = L["model_N16"]
                x["realism_N16"] = dict(variety=variety(G), one_nna=one_nna(Gte[:300], G), tpkl=tpkl(Gte[:300], G),
                                        copy_rate=float((nearest_iou(G, tr["G"]) >= 0.95).mean()))
                if "null_N16" in L: x["null_realism_N16"] = dict(one_nna=one_nna(Gte[:300], L["null_N16"]), tpkl=tpkl(Gte[:300], L["null_N16"]))
            r[ver] = x
        if len(Gte) >= 600: r["real_heldout"] = dict(one_nna=one_nna(Gte[:300], Gte[300:600]), tpkl=tpkl(Gte[:300], Gte[300:600]))
        out[m] = r; run.metrics[m] = r; run.save(); run.log(json.dumps(r, default=float))
        del tr, te
    pl = {}
    for ver in ("tt", "pca"):
        for n in (1, 16):
            a, b = pooled.get((ver, "model", n), []), pooled.get((ver, "null", n), [])
            if a: pl[f"{ver}_N{n}"] = dict(model=float(np.mean(a)), null=float(np.mean(b)), model_median=float(np.median(a)),
                                          null_median=float(np.median(b)), p=p(a, b), n=len(a))
    run.metrics["pooled"] = pl; run.save(); run.log("pooled", json.dumps(pl))
    run.log("done", run.dir)
