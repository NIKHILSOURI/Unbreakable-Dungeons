"""Shared evaluation: sample routes, best-of-N detail (model) and the same-N null (random real detail), guarantee,
cascade records, quality stats. Used by every experiment script so all numbers come from the same code."""
import numpy as np, torch
from .route import rebuild
from .postprocess import guarantee, tube_arrays
from .metrics import level_stats, feature_gap

QKEYS = ["air_frac", "walk_frac", "air_components", "air_specks", "floating_solid", "reach_frac", "junctions", "dead_ends"]
RKEYS = ["guarantee_share", "playable_before", "playable_final", "repaired", "tube_violations", "route_copied", "cleanup_share"]


def run_eval(model, fmt, basis, qz, Qnull, train_routes, n_routes, Ns, T=1.0, seed=0, cleanup_fn=None, D=32, dev="cuda",
             keep_levels=12):
    gen = torch.Generator(device=dev); gen.manual_seed(1000 + seed)
    base = model.sample(fmt, n_routes, T=T, generator=gen)
    rng = np.random.default_rng(2000 + seed); Nmax = max(Ns); M = fmt.M
    res = {f"{k}_N{n}": [] for k in ("model", "null") for n in Ns}; lv = {n: [] for n in Ns}
    for r in range(n_routes):
        wps, _ = fmt.parse(base[r].tolist())
        path, _ = rebuild(wps, D); zz, yy, xx, kk = tube_arrays(path, dev)
        pref = base[r:r + 1, :fmt.route_len + 1].repeat(Nmax, 1)
        Qm = model.sample(fmt, Nmax, T=T, prefix=pref, generator=gen)[:, fmt.route_len + 1:] - fmt.OFF
        Qn = Qnull[torch.as_tensor(rng.integers(0, len(Qnull), Nmax), device=dev)]
        copied = tuple(base[r, :fmt.route_len].tolist()) in train_routes
        for kind, Q in (("model", Qm), ("null", Qn)):
            grids = basis.decode_t(qz.dq_t(Q), M); viol = (grids[:, zz, yy, xx] != kk.to(torch.int8)).sum(1).cpu().numpy()
            for n in Ns:
                b = int(np.argmin(viol[:n])); raw = grids[b].cpu().numpy()
                fin, rec, wit = guarantee(raw, wps, D, cleanup_fn=cleanup_fn)
                rec["tube_violations"] = int(viol[b]); rec["route_copied"] = copied
                rec["cleanup_share"] = rec.get("cleanup_changed", 0) / rec["open_cells"]
                res[f"{kind}_N{n}"].append(rec)
                if kind == "model": lv[n].append((raw, fin, rec, wit))
    agg = {k: {m: float(np.mean([x[m] for x in v])) for m in RKEYS} for k, v in res.items()}
    return agg, lv


def quality(levels, real_stats, n):
    st = [level_stats(fin, rec["start"]) for raw, fin, rec, wit in levels[:n]]
    q = {k: float(np.mean([s[k] for s in st])) for k in QKEYS}
    q["feature_gap"] = feature_gap(real_stats, st, QKEYS)["mean"]; return q
