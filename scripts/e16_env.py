"""E16 summary per environment (dungeons = v2 reference, caves, towers), on the latest e16_<env>_s{0,1,2} runs:
- basis transfer: air IoU of 300 real test levels decoded from the first 128 TT coefficients, with the dungeon basis and
  with the environment's own basis (unquantised codes);
- real test levels through the guarantee (connect): mean share, checker ok (100 levels);
- realism of the final levels (3 seeds x 100): variety, 1-NNA and TPKL against 300 real test levels, copy rate against
  all training levels; held-out real levels (test 300:600) as the reference row.
python -u e16_env.py [caves towers]"""
import os, sys, glob, json
import numpy as np, torch
from common import Run, ROOT
from ugen.qtt import TTBasis
from ugen.novelty import variety, nearest_iou, one_nna, tpkl
from ugen.guarantee_v2 import guarantee_v2
from ugen.cleanup import make_cleanup
from e5_ladder import route_wps

if __name__ == "__main__":
    envs = sys.argv[1:] or ["caves", "towers"]; run = Run("e16_env", dict(envs=envs))
    cf = make_cleanup(specks=True, debris=True, prune=True, connect=True)
    tt_dun = TTBasis.load(os.path.join(ROOT, "data", "basis_v2_R512_M512.pt"))
    for env in ["v2"] + envs:
        ld = lambda s: dict(np.load(os.path.join(ROOT, "data", f"{env}_{s}.npz"), allow_pickle=True))
        tr, te = ld("train"), ld("test"); Gte = te["G"]; r = dict(env=env)

        def iou(basis):
            C = basis.encode(Gte[:300]); C[:, 128:] = 0.0; R = basis.decode(C); A, B = R == 0, Gte[:300] == 0
            return float(np.mean((A & B).sum((1, 2, 3)) / np.maximum(1, (A | B).sum((1, 2, 3)))))
        r["iou128_dungeon_basis"] = iou(tt_dun)
        if env != "v2": r["iou128_own_basis"] = iou(TTBasis.load(os.path.join(ROOT, "data", f"basis_{env}_R512_M512.pt")))
        sh = []
        for i in range(100):
            w = route_wps([tuple(int(v) for v in c) for c in te["WALK"][i]], te["OBJ"][i])
            g, o, rec, walk = guarantee_v2(Gte[i], w, te["OBJ"][i], 32, cleanup_fn=cf); sh.append((rec["guarantee_share"], rec["checker_ok"]))
        r["real_share"] = float(np.mean([s for s, _ in sh])); r["real_checker_ok"] = float(np.mean([k for _, k in sh]))
        r["air_frac"] = float((Gte == 0).mean()); r["stair_frac"] = float((Gte == 2).mean())
        rows = {"real_heldout": Gte[300:600]}
        if env != "v2":
            files = [sorted(glob.glob(os.path.join(ROOT, "results", f"e16_{env}_s{s}", "*", f"levels_seed{s}_connect_k128.npz")))[-1:] for s in (0, 1, 2)]
            data = [dict(np.load(f[0], allow_pickle=True)) for f in files if f]
            for k in ("model_N1", "model_N16", "null_N16"):
                if data: rows[k] = np.concatenate([d[k] for d in data])
        r["rows"] = {}
        for k, G in rows.items():
            x = dict(n=len(G), variety=variety(G), one_nna=one_nna(Gte[:300], G), tpkl=tpkl(Gte[:300], G))
            if k.startswith("model"): x["copy_rate"] = float((nearest_iou(G, tr["G"]) >= 0.95).mean())
            r["rows"][k] = x
        run.metrics[env] = r; run.save(); run.log(json.dumps(r, default=float))
        del tr, te; torch.cuda.empty_cache()
    run.log("done", run.dir)
