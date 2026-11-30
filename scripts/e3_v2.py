"""E3 (v2): train the small transformer on generator-v2 dungeons with objects; sample route + objects + detail;
best-of-N detail on the GPU against the same-N null; object guarantee; quality; gallery; export for the 3D viewer.
python -u e3_v2.py ../configs/e3_v2.yaml"""
import sys, os, json, time
import numpy as np, torch, yaml
from common import Run, ROOT
from ugen.qtt import TTBasis, PCABasis
from ugen.tokens import Quantizer
from ugen.tokens_v2 import SeqV2
from ugen.model import LevelTransformer, SIZES
from ugen.fullgraph import FullGraphSampler
from ugen import share_pool
from ugen.e8 import e8_fields
from ugen.train import train, val_loss
from ugen.route import waypoints, rebuild, tube, lock
from ugen.guarantee_v2 import guarantee_v2, objects_to_table
from ugen.cleanup import make_cleanup
from ugen.metrics import level_stats, feature_gap
from ugen.evaluate import QKEYS
from ugen import render
from scipy import ndimage
from scipy.stats import wilcoxon
S6 = ndimage.generate_binary_structure(3, 1)

cfg = yaml.safe_load(open(sys.argv[1])); run = Run(cfg["exp"], cfg); dev = "cuda"; D = 32
DATA = cfg.get("data", "v2")                         # E16: environment data (data/<env>_train.npz), its own TT basis
ld = lambda s: dict(np.load(os.path.join(ROOT, "data", f"{DATA}_{s}.npz"), allow_pickle=True))
tr, te = ld("train"), ld("test")
Gtr, Otr, Wtr = tr["G"], tr["OBJ"], tr["WALK"]; Gte, Ste, Ote = te["G"], te["S"], te["OBJ"]
run.log("v2 data", len(Gtr), len(Gte))

bfile = os.path.join(ROOT, "data", f"basis_{DATA}_R{cfg['R']}_M{cfg['Mb']}.pt")
PCA = cfg.get("tokenizer") == "pca"                  # task 1: the version without TT (dense PCA columns, E5 B4)
if PCA: basis = PCABasis(torch.load(os.path.join(ROOT, cfg["pca_basis"])).to(dev), D); tt = TTBasis.load(bfile)
elif os.path.exists(bfile): basis = TTBasis.load(bfile)
else:
    R = cfg["R"]; t0 = time.time()
    basis = TTBasis.fit(lambda: [Gtr[i:i + 500] for i in range(0, len(Gtr), 500)], D, [8, min(64, R), min(512, R), R, R, cfg["Mb"]])
    basis.save(bfile); run.log(f"basis fit on {len(Gtr)} levels in {time.time() - t0:.0f}s")
run.log("basis numbers", basis.numbers() / 1e6, "M")
C = basis.encode(Gtr); fmt = SeqV2(NW=cfg["NW"], M=cfg["M"]); RESID = bool(cfg.get("residual"))
ROCK = np.full((D, D, D), 1, np.int8)


def route_wps(walk, T):
    sp = {tuple(int(v) for v in T[j, 1:4]) for j in range(4) if T[j, 0] == 1}
    wp = set(waypoints(walk)); return [tuple(int(v) for v in c) for c in walk if tuple(c) in wp or tuple(c) in sp]


def anchor_codes(wps_list):
    """Route-anchored code: the TT code of the route carved into solid rock (exact, computed, not sampled)."""
    grids = np.stack([lock(ROCK, rebuild(w, D)[0]) for w in wps_list])
    return basis.encode(grids)[:, :cfg["M"]]


W_all, keep = [], []
for i in range(len(Gtr)):
    w = route_wps([tuple(c) for c in Wtr[i]], Otr[i])
    if len(w) <= cfg["NW"]: W_all.append(w); keep.append(i)
Ctgt = C[keep][:, :cfg["M"]]
if RESID:
    A = anchor_codes(W_all); Ctgt = Ctgt - A; run.log("residual mode: anchor codes computed for", len(A), "routes")
qz = Quantizer(Ctgt, cfg["M"]); Qk = qz.q(Ctgt)
rows = [fmt.build(w, Otr[i], Qk[j]) for j, (w, i) in enumerate(zip(W_all, keep))]
Q = None
run.log(f"sequences: {len(rows)} of {len(Gtr)} (NW={cfg['NW']}), length {fmt.L}")
data = torch.tensor(np.array(rows), device=dev); data = torch.cat([torch.full((len(data), 1), fmt.BOS, device=dev), data], 1)
ntr = int(0.95 * len(data)); train_routes = {tuple(r[3:3 + 3 * cfg["NW"]]) for r in data[:ntr].tolist()}
nbasis, nqz, Qnull = basis, qz, torch.tensor(Qk[:2000], device=dev)
if PCA:                                              # the null stays random real TT detail (all 512 tokens), as for the TT model
    Ct = tt.encode(Gtr)[keep][:, :512]; nqz = Quantizer(Ct, 512); nbasis = tt; Qnull = torch.tensor(nqz.q(Ct)[:2000], device=dev)
run.metrics["basis_numbers"] = basis.numbers(); run.metrics["basis_MB_fp32"] = basis.numbers() * 4 / 2 ** 20
real_stats = [level_stats(Gte[i], tuple(Ste[i])) for i in range(cfg["n_quality"])]
run.metrics["real_quality"] = {k: float(np.mean([s[k] for s in real_stats])) for k in QKEYS}

_SAMPLERS = {}
_POOL = []
DUMP = []


def get_pool():
    if not _POOL: _POOL.append(share_pool.make_pool(cfg.get("cpu_workers", 12)))
    return _POOL[0]


def fsample(model, n, prefix=None, gen=None, dT=None, stop=None):
    """Whole-sequence CUDA-graph sampler (one graph per batch size and prefix length; same model weights in place)."""
    if n not in _SAMPLERS:
        if len(_SAMPLERS) >= 2: _SAMPLERS.clear(); torch.cuda.empty_cache()
        _SAMPLERS[n] = FullGraphSampler(model, fmt, n)
    return _SAMPLERS[n].sample(T=cfg["T"], prefix=prefix, generator=gen, detail_T=dT, stop=stop)


RK = ["guarantee_share", "cleanup_share", "playable_before", "playable_final", "checker_ok", "repaired", "keys_in_order",
      "seal_share", "danger_moved", "chest_moved", "tube_violations", "route_copied"]


def evaluate(model, seed, tag, cleanup_fn, export=False, ev=None):
    ev = ev or {}; dT = ev.get("detail_T", cfg.get("detail_T")); sel = ev.get("select", cfg.get("select"))
    gen = torch.Generator(device=dev); ro = cfg.get("route_offset", 0); gen.manual_seed(1000 + seed + ro); rng = np.random.default_rng(2000 + seed + ro)
    kp = ev.get("keep", cfg.get("keep")); nkp = ev.get("null_keep", cfg.get("null_keep"))   # detail tokens used (coarse to fine)
    stop = fmt.det_start + kp if kp else None
    base = fsample(model, cfg["n_routes"], gen=gen, dT=dT, stop=stop)
    Ns = cfg["Ns"]; Nmax = max(Ns); res = {f"{k}_N{n}": [] for k in ("model", "null") for n in Ns}; keep_lv = []
    LVS = {}                                       # final levels per (kind, N) when ev['save_levels']
    CH = cfg.get("eval_chunk", 25); QM = []                 # all detail versions for all routes, in equal-size chunks
    for c in range(0, len(base), CH):
        pre = base[c:c + CH, :fmt.det_start].repeat_interleave(Nmax, 0)
        QM.append(fsample(model, len(pre), prefix=pre, gen=gen, dT=dT, stop=stop)[:, fmt.det_start:fmt.det_start + fmt.M] - fmt.OFF)
    QM = torch.cat(QM).view(len(base), Nmax, fmt.M)
    for r in range(len(base)):
        p = fmt.parse(base[r].tolist()); wps, T = p["wps"], p["obj"]
        if len(wps) < 2: continue
        path, _ = rebuild(wps, D); req = tube(path)
        zz, yy, xx, kk = [torch.tensor(a, device=dev) for a in zip(*[(z, y, x, k) for (z, y, x), k in req.items()])]
        Qm = QM[r]
        Qn = Qnull[torch.as_tensor(rng.integers(0, len(Qnull), Nmax), device=dev)]
        copied = tuple(base[r, 2:2 + 3 * cfg["NW"]].tolist()) in train_routes
        anc = torch.as_tensor(anchor_codes([wps])[0], device=dev) if RESID else 0.0
        for kind, QQ in (("model", Qm), ("null", Qn)):
            q_, b_ = (qz, basis) if kind == "model" else (nqz, nbasis)
            cq = q_.dq_t(QQ) + anc; k_ = kp if kind == "model" else nkp
            if k_: cq[:, k_:] = 0.0                   # shorter level code: the missing fine columns are zero
            grids = b_.decode_t(cq, cq.shape[1]); viol = (grids[:, zz, yy, xx] != kk.to(torch.int8)).sum(1).cpu().numpy().astype(float)
            if sel == "share":                      # rank by the real guarantee share (all candidates guaranteed on the CPU pool)
                gn = grids.cpu().numpy()
                outs = get_pool().map(share_pool.full, [(gn[j], wps, T, D, ev.get("cleanup")) for j in range(Nmax)])
                sh = np.array([o[2]["guarantee_share"] for o in outs])
                if ev.get("dump"):                  # every candidate's breakdown, for diagnosis
                    DUMP.append(dict(route=r, kind=kind, share=sh, viol=viol.copy(),
                                     raw_air=np.array([(x == 0).sum() for x in gn]),
                                     open_cells=np.array([o[2]["open_cells"] for o in outs]),
                                     changed=np.array([(o[0] != x).sum() for o, x in zip(outs, gn)]),
                                     cleanup=np.array([o[2]["cleanup_changed"] for o in outs]),
                                     seal=np.array([o[2]["seal_cells"] for o in outs]),
                                     regions=np.array([ndimage.label(x == 0, S6)[1] for x in gn]),
                                     route_len=outs[0][2]["route_len"], wps=wps, T=T, raw=gn.astype(np.int8),
                                     codes=cq.float().cpu().numpy().astype(np.float32)))
                for n in Ns:
                    b = int(np.argmin(sh[:n])); raw = gn[b]; g, o, rec, walk = outs[b]
                    if ev.get("save_levels"): LVS.setdefault(f"{kind}_N{n}", []).append((g, rec["start"], wps))
                    if ev.get("e8"): rec = dict(rec, **e8_fields(g, o, rec))
                    rec["tube_violations"] = int(viol[b]); rec["route_copied"] = copied
                    res[f"{kind}_N{n}"].append(rec)
                    if kind == "model" and n == Nmax: keep_lv.append((raw, g, o, rec, walk))
                continue
            if sel == "clean":                      # also prefer candidates with fewer separate open pockets
                gn = grids.cpu().numpy()
                pockets = np.array([ndimage.label(x == 0, S6)[1] for x in gn], float)
                viol = viol + cfg.get("pocket_weight", 4.0) * np.maximum(pockets - 1, 0)
            for n in Ns:
                b = int(np.argmin(viol[:n])); raw = grids[b].cpu().numpy()
                g, o, rec, walk = guarantee_v2(raw, wps, T, D, cleanup_fn=cleanup_fn)
                rec["tube_violations"] = int(viol[b]); rec["route_copied"] = copied
                res[f"{kind}_N{n}"].append(rec)
                if kind == "model" and n == Nmax: keep_lv.append((raw, g, o, rec, walk))
    if LVS:
        np.savez_compressed(run.path(f"levels_{tag}.npz"), **{k: np.stack([x[0] for x in v]) for k, v in LVS.items()},
                            **{f"S_{k}": np.array([x[1] for x in v]) for k, v in LVS.items()},
                            **{f"W_{k}": np.array([np.array(x[2]) for x in v], dtype=object) for k, v in LVS.items()})
    if DUMP:
        import pickle; pickle.dump(DUMP, open(run.path(f"dump_{tag}.pkl"), "wb")); DUMP.clear()
    agg = {k: {m: float(np.mean([float(x[m]) for x in v])) for m in RK} for k, v in res.items() if v}
    if ev.get("e8"):
        E8K = ["n_doors", "doors_nec_before", "doors_nec_after", "n_chests", "chests_reachable", "doors_dropped", "hazards", "disjoint_paths", "cycle_rank"]
        for k, v in res.items():
            if v and "n_doors" in v[0]: agg[k]["e8"] = {m: float(np.sum([x[m] for x in v])) for m in E8K} | {"levels": len(v),
                "paths_ge2": float(np.mean([x["disjoint_paths"] >= 2 for x in v])), "cycle_rank_mean": float(np.mean([x["cycle_rank"] for x in v]))}
    per = {k: [float(x["guarantee_share"]) for x in v] for k, v in res.items()}      # paired by route (same index = same route)
    paired = {}
    for n in Ns:
        a, b = np.array(per[f"model_N{n}"]), np.array(per[f"null_N{n}"]); d = a - b
        p = float(wilcoxon(a, b).pvalue) if np.any(d != 0) else 1.0
        paired[f"N{n}"] = dict(mean_diff=float(d.mean()), model_better=float((d < 0).mean()), null_better=float((d > 0).mean()), p_wilcoxon=p)
    run.log(tag, "paired", json.dumps({k: {m: round(v, 5) for m, v in x.items()} for k, x in paired.items()}))
    st = [level_stats(g, rec["start"]) for raw, g, o, rec, walk in keep_lv[:cfg["n_quality"]]]
    q = {k: float(np.mean([s[k] for s in st])) for k in QKEYS}; q["feature_gap"] = feature_gap(real_stats, st, QKEYS)["mean"]
    run.metrics[f"{tag}"] = dict(cascade=agg, quality=q, paired=paired, per_route=per); run.save()
    run.log(tag, json.dumps({k: [round(v["guarantee_share"], 4), round(v["playable_final"], 3), round(v["checker_ok"], 3)] for k, v in agg.items()}))
    run.log(tag, "quality", json.dumps({k: round(v, 4) for k, v in q.items()}))
    lv = keep_lv[:8]
    render.grid([(g, rec["start"], rec["goal"], None, o) for raw, g, o, rec, walk in lv], run.path(f"gallery_{tag}.png"), cols=4,
                titles=[f"share {rec['guarantee_share']:.1%}, {rec['n_pairs']} key/door" for raw, g, o, rec, walk in lv], dpi=110)
    if export:
        ex = keep_lv[:cfg["n_export"]]
        np.savez_compressed(run.path(f"generated_{tag}.npz"), G=np.stack([g for _, g, _, _, _ in ex]),
                            S=np.array([rec["start"] for *_, rec, _ in ex]), T=np.array([rec["goal"] for *_, rec, _ in ex]),
                            OBJ=np.stack([objects_to_table(o) for _, _, o, _, _ in ex]),
                            WALK=np.array([w for *_, w in ex], dtype=object),
                            TITLE=np.array([f"Generated #{j + 1} ({tag.split('_', 1)[1]}, best of {Nmax}, guarantee {rec['guarantee_share']:.1%})" for j, (*_, rec, _) in enumerate(ex)]))
    return agg, q


for seed in cfg["seeds"]:
    torch.manual_seed(seed); model = LevelTransformer(fmt.V, fmt.L, **SIZES[cfg["size"]]).to(dev)
    run.log(f"seed {seed}: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params")
    t0 = time.time()
    lp = (cfg.get("load_map") or {}).get(seed) or (cfg["load"].format(seed=seed) if cfg.get("load") else None)
    if lp and not os.path.isabs(lp): lp = os.path.join(ROOT, lp)               # config paths are relative to the repo root
    if lp:
        model.load_state_dict(torch.load(lp)); run.log("loaded", lp)
    else:
        def ckpt(step):                                  # E4: evaluate at chosen training steps (same evals as the end)
            if step in set(cfg.get("checkpoints", [])) and step != cfg["steps"]:
                run.log(f"checkpoint step {step}: val loss {val_loss(model, data[ntr:]):.3f}")
                for ev in cfg["evals"]:
                    evaluate(model, seed, f"seed{seed}_step{step}_{ev['name']}", make_cleanup(**ev["cleanup"]) if ev.get("cleanup") else None, ev=ev)
                _SAMPLERS.clear(); torch.cuda.empty_cache()
        train(model, data[:ntr], cfg["steps"], lr=cfg["lr"], batch=cfg["batch"], cosine=cfg["cosine"], clip=cfg["clip"],
              bf16=cfg["bf16"], seed=seed, log=run.log, log_every=1000, callback=ckpt if cfg.get("checkpoints") else None)
        torch.save(model.state_dict(), run.path(f"model_seed{seed}.pt"))
    run.log(f"model ready in {time.time() - t0:.0f}s, val loss {val_loss(model, data[ntr:]):.3f}")
    st = cfg.get("selftrain")
    if st and cfg.get("eval_before"):                        # the same evaluation on the model before self-training
        for ev in cfg["evals"]:
            cfn = make_cleanup(**ev["cleanup"]) if ev.get("cleanup") else None
            evaluate(model, seed, f"seed{seed}_base_{ev['name']}", cfn, ev=ev)
    if st:                                                   # one round of self-training on the model's own best-of-N levels
        t1 = time.time(); gen = torch.Generator(device=dev); gen.manual_seed(5000 + seed + 17 * cfg.get('round', 1)); picked, rates, vio_k, pk_k, pend = [], [], [], [], []
        for bi in range(st["routes"] // st["batch_routes"]):
            base = fsample(model, st["batch_routes"], gen=gen)
            pref = base[:, :fmt.det_start].repeat_interleave(st["N"], 0)
            full = fsample(model, len(pref), prefix=pref, gen=gen)
            for r in range(st["batch_routes"]):
                p = fmt.parse(base[r].tolist())
                if len(p["wps"]) < 2: continue
                req = tube(rebuild(p["wps"], D)[0])
                zz, yy, xx, kk = [torch.tensor(a, device=dev) for a in zip(*[(z, y, x, k) for (z, y, x), k in req.items()])]
                cand = full[r * st["N"]:(r + 1) * st["N"]]
                QQ = cand[:, fmt.det_start:fmt.det_start + fmt.M] - fmt.OFF
                anc = torch.as_tensor(anchor_codes([p["wps"]])[0], device=dev) if RESID else 0.0
                cq = qz.dq_t(QQ) + anc
                if st.get("keep"): cq[:, st["keep"]:] = 0.0
                grids = basis.decode_t(cq, fmt.M)
                viol = (grids[:, zz, yy, xx] != kk.to(torch.int8)).float().mean(1).cpu().numpy()
                pw = st.get("pocket_weight", 0.0); pk = np.zeros(len(viol))
                if pw:                                   # separate open pockets, counting the route's open cells as open
                    gn = grids.cpu().numpy() == 0; ta = [(z, y, x) for (z, y, x), k in req.items() if k == 0]
                    if ta: ix = np.array(ta).T; gn[:, ix[0], ix[1], ix[2]] = True
                    mn = st.get("pocket_min", 8)
                    def npock(x):                        # open pockets of at least mn cells (specks are removed by cleanup anyway)
                        lab, k = ndimage.label(x, S6); return max(int((np.bincount(lab.ravel())[1:] >= mn).sum()) - 1, 0)
                    pk = np.array([npock(x) for x in gn], float)
                score = viol + pw * pk
                if st.get("keep_by") == "share":         # the real objective: guarantee share after the full guarantee
                    pend.append((cand, grids.cpu().numpy(), p["wps"], p["obj"], viol, pk)); continue
                b = int(score.argmin()); picked.append(cand[b]); rates.append(float(score[b])); vio_k.append(float(viol[b])); pk_k.append(pk[b])
            if pend:
                tasks = [(gn[j], wps, T, D, st.get("cleanup")) for _, gn, wps, T, _, _ in pend for j in range(len(gn))]
                sh = np.array(get_pool().map(share_pool.share, tasks, chunksize=4)).reshape(len(pend), -1)
                for (cand, _, _, _, viol, pk), s in zip(pend, sh):
                    b = int(s.argmin()); picked.append(cand[b]); rates.append(float(s[b])); vio_k.append(float(viol[b])); pk_k.append(pk[b])
                pend.clear()
            if bi % 20 == 0: run.log(f"  self-train sampling {len(picked)} routes ({time.time() - t1:.0f}s)")
        rates = np.array(rates); thr = np.quantile(rates, st["keep_quantile"])
        syn = torch.stack([p for p, rt in zip(picked, rates) if rt <= thr])
        syn = torch.cat([torch.full((len(syn), 1), fmt.BOS, device=dev), syn], 1)
        vio_k, pk_k = np.array(vio_k), np.array(pk_k); km = rates <= thr
        run.log(f"self-train: kept {len(syn)} of {len(picked)} (score <= {thr:.3f}; kept: violation rate {vio_k[km].mean():.3f}, extra pockets {pk_k[km].mean():.2f}; "
                f"all picked: {vio_k.mean():.3f}, {pk_k.mean():.2f})")
        mix = torch.cat([syn, data[:ntr][torch.randperm(ntr, device=dev)[:len(syn)]]])
        _SAMPLERS.clear(); torch.cuda.empty_cache()
        train(model, mix, st["steps"], lr=st["lr"], batch=cfg["batch"], cosine=True, clip=cfg["clip"], bf16=cfg["bf16"],
              seed=seed + 100, log=run.log, log_every=500)
        torch.save(model.state_dict(), run.path(f"model_seed{seed}_selftrain.pt"))
        run.metrics[f"seed{seed}_selftrain"] = dict(kept=len(syn), sampled=len(picked), thr=float(thr), minutes=(time.time() - t1) / 60,
                                                     kept_violation=float(vio_k[km].mean()), kept_pockets=float(pk_k[km].mean()))
        run.log(f"self-training done in {(time.time() - t1) / 60:.1f} min, val loss {val_loss(model, data[ntr:]):.3f}")
    _SAMPLERS.clear(); torch.cuda.empty_cache()
    for ev in cfg["evals"]:
        cfn = make_cleanup(**ev["cleanup"]) if ev.get("cleanup") else None
        evaluate(model, seed, f"seed{seed}_{ev['name']}", cfn, export=ev.get("export", False) and seed == cfg["seeds"][0], ev=ev)
run.metrics["peak_gpu_MB"] = torch.cuda.max_memory_allocated() / 2 ** 20; run.save()
for _p in _POOL: _p.close(); _p.join()
run.log("done", run.dir)
