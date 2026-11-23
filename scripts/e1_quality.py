"""Quality sweep (seed 0): which settings make generated dungeons look most like real ones, at what guarantee cost.
Models are trained once per model spec; each eval spec reuses a trained model.  python -u e1_quality.py ../configs/e1_quality.yaml"""
import sys, os, json
import numpy as np, torch, yaml
from common import Run, v1_data, ROOT
from ugen.qtt import TTBasis
from ugen.tokens import Quantizer, SeqFormat
from ugen.model import LevelTransformer, SIZES
from ugen.train import train, val_loss
from ugen.cleanup import make_cleanup
from ugen.evaluate import run_eval, quality, QKEYS
from ugen.metrics import level_stats
from ugen import render

cfg = yaml.safe_load(open(sys.argv[1])); run = Run(cfg["exp"], cfg); dev = "cuda"; D, NW = 32, 21
Gb, _, _, _ = v1_data("basis", 2000, 1); Gt, St, Tt, Wt = v1_data("test", 300, 2); Gg, Sg, Tg, Wg = v1_data("gen", 10000, 7)
keep = [i for i, w in enumerate(Wg) if len(w) <= NW]
real_stats = [level_stats(Gt[i], tuple(St[i])) for i in range(cfg["n_quality"])]
run.metrics["real_quality"] = {k: float(np.mean([s[k] for s in real_stats])) for k in QKEYS}; run.log("real", run.metrics["real_quality"])
bases, models = {}, {}


def get_basis(R, Mb):
    if (R, Mb) not in bases:
        f = os.path.join(ROOT, "data", f"basis_v1_R{R}_M{Mb}.pt")
        if os.path.exists(f): b = TTBasis.load(f)
        else:
            b = TTBasis.fit(lambda: [Gb[i:i + 500] for i in range(0, 2000, 500)], D, [8, min(64, R), min(512, R), R, R, Mb]); b.save(f)
        Cg = b.encode(Gg); bases[(R, Mb)] = (b, Cg); run.log(f"basis R={R} Mb={Mb}: {b.numbers() / 1e6:.2f}M numbers")
    return bases[(R, Mb)]


def get_model(spec):
    name = spec["name"]
    if name in models: return models[name]
    b, Cg = get_basis(spec["R"], spec["Mb"]); M = spec["M"]; qz = Quantizer(Cg, M); fmt = SeqFormat(D, NW, M)
    RT = np.array([fmt.route_tokens(Wg[i]) for i in keep]); QQ = qz.q(Cg[keep])
    data = torch.tensor(fmt.build(RT, QQ), device=dev); ntr = int(0.95 * len(data))
    torch.manual_seed(cfg["seed"]); model = LevelTransformer(fmt.V, fmt.L, **SIZES[spec["size"]]).to(dev)
    run.log(f"train {name}: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params, seq {fmt.L}, {spec['steps']} steps")
    train(model, data[:ntr], spec["steps"], lr=spec["lr"], batch=spec["batch"], cosine=spec["cosine"], clip=spec["clip"],
          bf16=spec["bf16"], seed=cfg["seed"], log=run.log, log_every=2000)
    vl = val_loss(model, data[ntr:]); run.log(f"{name} val loss {vl:.3f}")
    torch.save(model.state_dict(), run.path(f"model_{name}.pt"))
    models[name] = dict(model=model, fmt=fmt, qz=qz, basis=b, Qnull=torch.tensor(QQ[:2000], device=dev),
                        train_routes={tuple(r) for r in RT.tolist()}, val=vl)
    return models[name]


specs = {m["name"]: m for m in cfg["models"]}
for ev in cfg["evals"]:
    m = get_model(specs[ev["model"]]); cl = ev.get("cleanup")
    cfn = make_cleanup(**cl) if cl else None
    agg, lv = run_eval(m["model"], m["fmt"], m["basis"], m["qz"], m["Qnull"], m["train_routes"], cfg["n_routes"], cfg["Ns"],
                       T=ev.get("T", 1.0), seed=cfg["seed"], cleanup_fn=cfn)
    Nb = max(cfg["Ns"]); q = quality(lv[Nb], real_stats, cfg["n_quality"]); q1 = quality(lv[1], real_stats, cfg["n_quality"])
    run.metrics[ev["name"]] = dict(cascade=agg, quality_bestN=q, quality_N1=q1, val=m["val"])
    run.log(ev["name"], "shares", json.dumps({k: round(v["guarantee_share"], 4) for k, v in agg.items()}))
    run.log(ev["name"], f"N{Nb} quality", json.dumps({k: round(v, 4) for k, v in q.items()})); run.save()
    items = lv[Nb][:8]
    levels = [(fin, rec["start"], rec["goal"], None) for raw, fin, rec, wit in items]
    titles = [f"{ev['name']} share {rec['guarantee_share']:.1%}" for _, _, rec, _ in items]
    render.grid(levels, run.path(f"gallery_{ev['name']}.png"), cols=4, titles=titles, dpi=110)
run.log("done", run.dir)
