"""E5: who-built ladder. Every condition gets the same real test routes and object tables (paired by route).
  B2 real pair     : the level's own detail (quantised, first `keep` TT tokens)
  B1 random detail : detail of a random training level (all 512 TT tokens, the strongest null)
  ours (base/self) : our transformer writes `keep` detail tokens after the real route + objects (prefix-forced)
  B3 no-route      : same transformer trained on detail only (route and objects replaced by a constant); the route is
                     the BFS shortest path on its raw decode between the walkable cells nearest the real start and goal
                     (straight repair if disconnected)
  B4 PCA tokenizer : same transformer and format on dense-PCA codes (m = keep columns, same quantiser), real route prefix
All: connect cleanup + full guarantee, best of N ranked by real guarantee share, checker replay.
python -u e5_ladder.py ../configs/e5_ladder.yaml"""
import sys, os, time, json
import numpy as np, torch, yaml
from scipy.stats import wilcoxon
from common import Run, ROOT
from ugen.qtt import TTBasis, PCABasis
from ugen.tokens import Quantizer
from ugen.tokens_v2 import SeqV2
from ugen.model import LevelTransformer, SIZES
from ugen.fullgraph import FullGraphSampler
from ugen.train import train, val_loss
from ugen.route import waypoints
from ugen.validator import walkable, shortest_path
from ugen import share_pool

D = 32; dev = "cuda"
CK = dict(specks=True, debris=True, prune=True, connect=True)


def route_wps(walk, T):
    sp = {tuple(int(v) for v in T[j, 1:4]) for j in range(4) if T[j, 0] == 1}
    wp = set(waypoints(walk)); return [tuple(int(v) for v in c) for c in walk if tuple(c) in wp or tuple(c) in sp]


def nearest_walkable(g, c):
    best, bd = None, 1e9
    for z, y, x in zip(*np.nonzero(g == 0)):
        if walkable(g, z, y, x):
            d = abs(z - c[0]) + abs(y - c[1]) + abs(x - c[2])
            if d < bd: best, bd = (int(z), int(y), int(x)), d
    return best


def bfs_route(g, s, t):
    a, b = nearest_walkable(g, s), nearest_walkable(g, t)
    if a is None or b is None: return [s, t]
    p = shortest_path(g, a, b)
    if p is None: return [s, t]
    w = [tuple(int(v) for v in c) for c in waypoints(p)]
    return [s] + [c for c in w if c not in (s, t)] + [t]


if __name__ == "__main__":
    cfg = yaml.safe_load(open(sys.argv[1])); run = Run(cfg["exp"], cfg)
    tr = np.load(os.path.join(ROOT, "data", "v2_train.npz"), allow_pickle=True); Gtr, Otr, Wtr = tr["G"], tr["OBJ"], tr["WALK"]
    te = np.load(os.path.join(ROOT, "data", "v2_test.npz"), allow_pickle=True); Gte, Ote, Wte = te["G"], te["OBJ"], te["WALK"]
    NW, MB, keep, Ns = 32, 512, cfg["keep"], cfg["Ns"]; Nmax = max(Ns)
    W_all, kidx = [], []
    for i in range(len(Gtr)):
        w = route_wps([tuple(c) for c in Wtr[i]], Otr[i])
        if len(w) <= NW: W_all.append(w); kidx.append(i)
    tests = []
    for i in range(len(Gte)):
        w = route_wps([tuple(int(v) for v in c) for c in Wte[i]], Ote[i])
        if len(w) <= NW and len(tests) < cfg["n_routes"]: tests.append((i, w))
    pool = share_pool.make_pool(cfg.get("cpu_workers", 12))
    tt = TTBasis.load(os.path.join(ROOT, "data", "basis_v2_R512_M512.pt"))
    Ctt = tt.encode(Gtr)[kidx][:, :MB]; qtt = Quantizer(Ctt, MB); Qtt = qtt.q(Ctt)
    fmt512 = SeqV2(NW=NW, M=MB); fmtk = SeqV2(NW=NW, M=keep)
    Cte = qtt.q(tt.encode(Gte[[i for i, _ in tests]])[:, :MB])
    run.log(f"{len(tests)} test routes; TT basis {tt.numbers() / 1e6:.2f}M numbers")
    T0 = np.zeros((11, 6), np.int16); T0[:, 1:] = -1                 # all objects absent
    CANON = [(1, 0, 0), (1, 0, 1)]
    results = {}

    def guarantee_best(grid_sets, routes):
        """grid_sets[r]: (N, D,D,D) numpy candidates; routes[r]: list of wps per candidate or one wps. -> per-N shares."""
        tasks, idx = [], []
        for r, gs in enumerate(grid_sets):
            for j, g in enumerate(gs):
                w = routes[r][j] if isinstance(routes[r][0], list) else routes[r]
                tasks.append((g, w, Ote[tests[r][0]], D, CK)); idx.append((r, j))
        out = pool.map(share_pool.full, tasks, chunksize=4)
        sh = {}; ok = []
        for (r, j), o in zip(idx, out): sh.setdefault(r, []).append(o[2]["guarantee_share"]); ok.append(o[2]["checker_ok"] and o[2]["playable_final"])
        per = {n: [float(np.min(sh[r][:n])) for r in range(len(grid_sets))] for n in Ns if all(len(sh[r]) >= n for r in sh)}
        return per, float(np.mean(ok))

    def decode(qz, basis, Q, k):
        Q = torch.as_tensor(np.asarray(Q), device=dev); W = len(qz.lo)
        if Q.shape[1] < W: Q = torch.cat([Q, torch.zeros(len(Q), W - Q.shape[1], dtype=Q.dtype, device=dev)], 1)
        c = qz.dq_t(Q).clone(); c[:, k:] = 0.0
        return basis.decode_t(c, basis.M).cpu().numpy()

    def record(name, per, ok, seed):
        results.setdefault(name, {})[seed] = per
        run.log(name, f"seed {seed}", {f"N{n}": round(float(np.mean(v)), 4) for n, v in per.items()}, f"checker ok {ok:.3f}")
        run.metrics["results"] = results; run.save()

    def sample_detail(model, fmt, prefixes, k, seed):
        """prefixes: (n_routes, det_start) tokens. Returns (n_routes, Nmax, k) quantised detail."""
        fs = FullGraphSampler(model, fmt, cfg["chunk"] * Nmax); gen = torch.Generator(device=dev); gen.manual_seed(3000 + seed); out = []
        for c in range(0, len(prefixes), cfg["chunk"]):
            pre = torch.as_tensor(prefixes[c:c + cfg["chunk"]], device=dev)
            if len(pre) < cfg["chunk"]: pre = torch.cat([pre, pre[-1:].expand(cfg["chunk"] - len(pre), -1)])
            s = fs.sample(T=1.0, prefix=pre.repeat_interleave(Nmax, 0), generator=gen, stop=fmt.det_start + k)
            out.append(s[:, fmt.det_start:fmt.det_start + k].view(-1, Nmax, k) - fmt.OFF)
        del fs; torch.cuda.empty_cache()
        return torch.cat(out)[:len(prefixes)].cpu().numpy()

    def train_model(rows, fmt, seed, tag):
        f = run.path(f"model_{tag}_seed{seed}.pt"); torch.manual_seed(seed)
        m = LevelTransformer(fmt.V, fmt.L, **SIZES["M"]).to(dev)
        if cfg.get("reuse_from"):                    # reuse a baseline model trained by an earlier E5 run (same recipe)
            old = os.path.join(ROOT, cfg["reuse_from"], f"model_{tag}_seed{seed}.pt")
            if os.path.exists(old):
                m.load_state_dict(torch.load(old)); run.log(f"{tag} seed {seed}: reused {old}"); return m.eval()
        data = torch.tensor(np.array(rows), device=dev); data = torch.cat([torch.full((len(data), 1), fmt.BOS, device=dev), data], 1)
        ntr = int(0.95 * len(data)); t0 = time.time()
        train(m, data[:ntr], cfg["steps"], lr=6e-4, batch=48, cosine=True, clip=1.0, bf16=True, seed=seed, log=run.log, log_every=2000)
        run.log(f"{tag} seed {seed}: trained in {time.time() - t0:.0f}s, val loss {val_loss(m, data[ntr:]):.3f}")
        torch.save(m.state_dict(), f); return m.eval()

    for seed in cfg["seeds"]:
        rng = np.random.default_rng(2000 + seed)
        # B2 real pair (N=1 only: one detail per route)
        grids = [decode(qtt, tt, Cte[r:r + 1], keep) for r in range(len(tests))]
        per, ok = guarantee_best(grids, [w for _, w in tests]); record("B2_real_pair", {1: per[1]}, ok, seed)
        # B1 random real detail, all 512 tokens
        grids = [decode(qtt, tt, Qtt[rng.integers(0, 2000, Nmax)], MB) for _ in tests]
        per, ok = guarantee_best(grids, [w for _, w in tests]); record("B1_random_detail", per, ok, seed)
        # ours: base (E3d) and self-trained (E3l), real route + objects forced
        pre512 = np.array([fmt512.build(w, Ote[i], np.zeros(MB, int))[:fmt512.det_start] for i, w in tests])
        for name, path in (("ours_base", cfg["ours_base"][seed]), ("ours_selftrained", cfg["ours_self"][seed])):
            path = path if os.path.isabs(path) else os.path.join(ROOT, path)       # config paths are relative to the repo root
            m = LevelTransformer(fmt512.V, fmt512.L, **SIZES["M"]).to(dev); m.load_state_dict(torch.load(path)); m.eval()
            Q = sample_detail(m, fmt512, pre512, keep, seed); del m
            grids = [decode(qtt, tt, Q[r], keep) for r in range(len(tests))]
            per, ok = guarantee_best(grids, [w for _, w in tests]); record(name, per, ok, seed)
        # B3 no-route transformer (keep-token format, constant prefix)
        rows = [fmtk.build(CANON, T0, Qtt[j][:keep]) for j in range(len(kidx))]
        m = train_model(rows, fmtk, seed, "B3_noroute")
        pre = np.array([fmtk.build(CANON, T0, np.zeros(keep, int))[:fmtk.det_start]] * len(tests))
        Q = sample_detail(m, fmtk, pre, keep, seed); del m
        grids = [decode(qtt, tt, Q[r], keep) for r in range(len(tests))]
        routes = [[bfs_route(g, w[0], w[-1]) for g in gs] for gs, (_, w) in zip(grids, tests)]
        per, ok = guarantee_best(grids, routes); record("B3_no_route", per, ok, seed)
        # B4 PCA tokenizer (m = keep columns), same model/format, real route prefix
        fb = os.path.join(ROOT, "data", f"basis_v2_pca{keep}_fit4000.pt")
        if os.path.exists(fb): pca = PCABasis(torch.load(fb).to(dev), D)
        else:
            pca = PCABasis.fit(Gtr[np.sort(np.random.default_rng(0).choice(len(Gtr), 4000, replace=False))], D, keep); torch.save(pca.L().cpu(), fb)
        Cp = pca.encode(Gtr)[kidx]; qp = Quantizer(Cp, keep); Qp = qp.q(Cp)
        rows = [fmtk.build(w, Otr[i], Qp[j]) for j, (w, i) in enumerate(zip(W_all, kidx))]
        m = train_model(rows, fmtk, seed, "B4_pca")
        prek = np.array([fmtk.build(w, Ote[i], np.zeros(keep, int))[:fmtk.det_start] for i, w in tests])
        Q = sample_detail(m, fmtk, prek, keep, seed); del m
        grids = [decode(qp, pca, Q[r], keep) for r in range(len(tests))]
        per, ok = guarantee_best(grids, [w for _, w in tests]); record("B4_pca_tokenizer", per, ok, seed)
        run.metrics["pca_numbers"] = pca.numbers(); del pca; torch.cuda.empty_cache()
    # paired tests against ours_selftrained, pooled over seeds
    ref = results["ours_selftrained"]; summ = {}
    for name, d in results.items():
        for n in Ns:
            if any(n not in d[s] for s in d): continue
            A = np.concatenate([d[s][n] for s in sorted(d)]); B = np.concatenate([ref[s][n] for s in sorted(ref) if s in d])
            p = float(wilcoxon(A, B).pvalue) if name != "ours_selftrained" and np.any(A != B) else 1.0
            summ[f"{name}_N{n}"] = dict(mean=float(A.mean()), seed_means=[float(np.mean(d[s][n])) for s in sorted(d)], p_vs_ours=p,
                                        ours_better=float((B < A).mean()))
    run.metrics["summary"] = summ; run.save(); run.log(json.dumps(summ, indent=0)); run.log("done", run.dir)
    pool.close(); pool.join()
