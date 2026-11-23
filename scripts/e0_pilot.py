"""E0: reproduce the pilot on the GPU with fixed steps and 3 seeds; add best-of-N with its same-N null,
quality ('junk') metrics against real levels, and renders.  python -u scripts/e0_pilot.py configs/e0_pilot.yaml"""
import sys, os, json
import numpy as np, torch, yaml
from common import Run, v1_data, ROOT
from ugen.qtt import TTBasis
from ugen.tokens import Quantizer, SeqFormat
from ugen.model import LevelTransformer, SIZES
from ugen.train import train, val_loss
from ugen.postprocess import guarantee, tube_arrays
from ugen.route import rebuild, separate, lock
from ugen.metrics import level_stats, feature_gap
from ugen import render

cfg = yaml.safe_load(open(sys.argv[1])); run = Run(cfg["exp"], cfg); dev = "cuda"
D, M, NW = 32, cfg["M"], 21

# ---------------- data and basis ----------------
Gb, _, _, _ = v1_data("basis", 2000, 1)
Gt, St, Tt, Wt = v1_data("test", 300, 2)
Gg, Sg, Tg, Wg = v1_data("gen", 10000, 7)
run.log("data", len(Gb), len(Gt), len(Gg))
bfile = os.path.join(ROOT, "data", f"basis_v1_R{cfg['R']}_M{cfg['Mbasis']}.pt")
if os.path.exists(bfile): basis = TTBasis.load(bfile)
else:
    R = cfg["R"]; ranks = [8, min(64, R), min(512, R), R, R, cfg["Mbasis"]]
    basis = TTBasis.fit(lambda: [Gb[i:i + 500] for i in range(0, 2000, 500)], D, ranks); basis.save(bfile)
run.log("basis", basis.numbers() / 1e6, "M numbers, columns", basis.M)
Cg = basis.encode(Gg); qz = Quantizer(Cg, M); fmt = SeqFormat(D, NW, M)
keep = [i for i, w in enumerate(Wg) if len(w) <= NW]; run.log("routes kept", len(keep), "of", len(Wg))
RT = np.array([fmt.route_tokens(Wg[i]) for i in keep]); QQ = qz.q(Cg[keep])
data = torch.tensor(fmt.build(RT, QQ), device=dev); ntr = int(0.95 * len(data)); dtr, dva = data[:ntr], data[ntr:]
train_routes = {tuple(r) for r in RT.tolist()}
Qnull = torch.tensor(QQ[:2000], device=dev)            # null pool: real training detail (quantised)


def decode_Q(Q):
    return basis.decode_t(qz.dq_t(Q), M)


def evaluate(model, tag, n_routes, Ns, seed):
    """For n_routes sampled routes: N detail versions per route; keep min tube violations. Same for the null."""
    gen = torch.Generator(device=dev); gen.manual_seed(1000 + seed)
    base = model.sample(fmt, n_routes, T=cfg["T"], generator=gen)
    rng = np.random.default_rng(2000 + seed); Nmax = max(Ns)
    res = {f"{k}_N{n}": [] for k in ("model", "null") for n in Ns}; keep_lv = {}
    for r in range(n_routes):
        wps, _ = fmt.parse(base[r].tolist())
        path, _ = rebuild(wps, D); zz, yy, xx, kk = tube_arrays(path, dev)
        pref = base[r:r + 1, :fmt.route_len + 1].repeat(Nmax, 1)
        Qm = model.sample(fmt, Nmax, T=cfg["T"], prefix=pref, generator=gen)[:, fmt.route_len + 1:] - fmt.OFF
        Qn = Qnull[torch.as_tensor(rng.integers(0, len(Qnull), Nmax), device=dev)]
        for kind, Q in (("model", Qm), ("null", Qn)):
            grids = decode_Q(Q); viol = (grids[:, zz, yy, xx] != kk.to(torch.int8)).sum(1).cpu().numpy()
            for n in Ns:
                b = int(np.argmin(viol[:n])); raw = grids[b].cpu().numpy()
                fin, rec, wit = guarantee(raw, wps, D); rec["tube_violations"] = int(viol[b])
                rec["route_copied"] = tuple(base[r, :fmt.route_len].tolist()) in train_routes
                res[f"{kind}_N{n}"].append(rec)
                if kind == "model": keep_lv.setdefault(n, []).append((raw, fin, rec, wit))
    agg = {}
    for k, v in res.items():
        agg[k] = {m: float(np.mean([x[m] for x in v])) for m in ("guarantee_share", "playable_before", "playable_final", "repaired", "tube_violations", "route_copied")}
    return agg, keep_lv


real_stats = [level_stats(Gt[i], tuple(St[i])) for i in range(cfg["n_quality"])]
SK = ["air_frac", "walk_frac", "air_components", "air_specks", "floating_solid", "reach_frac", "junctions", "dead_ends"]
run.metrics["real_quality"] = {k: float(np.mean([s[k] for s in real_stats])) for k in SK}
run.log("real quality", run.metrics["real_quality"])
for seed in cfg["seeds"]:
    torch.manual_seed(seed)
    model = LevelTransformer(fmt.V, fmt.L, **SIZES[cfg["size"]]).to(dev)
    run.log(f"seed {seed}: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params, seq {fmt.L} tokens")
    train(model, dtr, cfg["steps"], lr=cfg["lr"], batch=cfg["batch"], warmup=100, cosine=cfg["cosine"],
          clip=cfg["clip"], bf16=cfg["bf16"], seed=seed, log=run.log, log_every=1000)
    vl = val_loss(model, dva); torch.save(model.state_dict(), run.path(f"model_seed{seed}.pt"))
    agg, lv = evaluate(model, f"seed{seed}", cfg["n_routes"], cfg["Ns"], seed)
    gq = {}
    for n in (1, max(cfg["Ns"])):
        st = [level_stats(fin, rec["start"]) for raw, fin, rec, wit in lv[n][:cfg["n_quality"]]]
        gq[f"N{n}"] = {k: float(np.mean([s[k] for s in st])) for k in SK}
        gq[f"N{n}"]["feature_gap"] = feature_gap(real_stats, st, SK)["mean"]
    run.metrics[f"seed{seed}"] = dict(val_loss=vl, cascade=agg, quality=gq)
    run.log(f"seed {seed} val {vl:.3f}"); run.log(json.dumps({k: round(v["guarantee_share"], 4) for k, v in agg.items()}))
    run.log("quality", json.dumps(gq)); run.save()
    # renders: 8 generated (best of N max) + 4 real, and a step-by-step for the first
    nb = max(cfg["Ns"]); items = lv[nb][:8]
    levels = [(fin, rec["start"], rec["goal"], None) for raw, fin, rec, wit in items]
    titles = [f"gen N={nb} share {rec['guarantee_share']:.1%}" + (" R" if rec["repaired"] else "") for _, _, rec, _ in items]
    levels += [(Gt[i], tuple(St[i]), tuple(Tt[i]), None) for i in range(4)]; titles += ["real test level"] * 4
    render.grid(levels, run.path(f"gallery_seed{seed}.png"), cols=4, titles=titles)
    raw, fin, rec, wit = items[0]; wps, _ = None, None
    render.grid([(raw, rec["start"], rec["goal"], None), (fin, rec["start"], rec["goal"], wit)], run.path(f"steps_seed{seed}.png"), cols=2,
                titles=["model output (raw decode)", "after guarantee + witness walk"])
    del model; torch.cuda.empty_cache()

# summary over seeds
keys = list(run.metrics[f"seed{cfg['seeds'][0]}"]["cascade"].keys())
run.metrics["summary"] = {k: {"share_mean": float(np.mean([run.metrics[f"seed{s}"]["cascade"][k]["guarantee_share"] for s in cfg["seeds"]])),
                              "share_sd": float(np.std([run.metrics[f"seed{s}"]["cascade"][k]["guarantee_share"] for s in cfg["seeds"]])),
                              "repair": float(np.mean([run.metrics[f"seed{s}"]["cascade"][k]["repaired"] for s in cfg["seeds"]])),
                              "final_playable": float(np.min([run.metrics[f"seed{s}"]["cascade"][k]["playable_final"] for s in cfg["seeds"]]))}
                          for k in keys}
run.log("SUMMARY", json.dumps(run.metrics["summary"], indent=0)); run.save(); run.log("done", run.dir)
