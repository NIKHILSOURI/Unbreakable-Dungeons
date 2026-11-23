"""De-risk tests for v5 (GPU). A: projection at M=128/256/1024. B: TT vs PCA at equal storage.
C: transformer at fixed steps on GPU + best-of-N selection vs best-of-N random-detail null + GPU timing."""
import os, sys, time, json, pickle, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
PILOT = sys.argv[1]; OUT = sys.argv[2]; PARTS = sys.argv[3] if len(sys.argv) > 3 else "ABC"
sys.path.insert(0, PILOT); os.environ["DSIZE"] = "32"
from skel import *                      # common (generator, walkable, playable, to_qtt) + skel (rebuild, lock, repair)
import scipy.sparse as sp, osqp
from scipy.ndimage import binary_dilation
dev = "cuda"; torch.manual_seed(0); np.random.seed(0)
T0 = time.time(); log = lambda *a: print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)
RES = json.load(open(f"{OUT}/results.json")) if os.path.exists(f"{OUT}/results.json") else {}
def save(): json.dump(RES, open(f"{OUT}/results.json", "w"), indent=1)
NV = D ** 3 * K; shape = tuple([8] * B + [K]); INVP = [0] + [int(i) + 1 for i in INV]

# ---------------- data ----------------
cache = f"{OUT}/data.pkl"
if os.path.exists(cache): basis_set, test = pickle.load(open(cache, "rb"))
else:
    basis_set, test = sample(2000, 1), sample(300, 2); pickle.dump((basis_set, test), open(cache, "wb"))
log("data", len(basis_set), len(test))
qtt = lambda gs: torch.tensor(np.stack([to_qtt(g).reshape(-1) for g in gs]), device=dev)
Xb = torch.cat([qtt([g for g, _, _ in basis_set[i:i+500]]) for i in range(0, 2000, 500)])
Xt = qtt([g for g, _, _ in test])

def fit_tt(X, ranks):
    cur = X.T.contiguous(); r = 1; cores = []
    for d, rk in zip([8] * B + [K], ranks):
        cur = cur.reshape(r * d, -1)
        w, U = torch.linalg.eigh((cur @ cur.T).double())
        U = U.flip(1)[:, :min(rk, U.shape[0])].float().contiguous()
        cores.append(U.reshape(r, d, -1)); cur = U.T @ cur; r = U.shape[1]
    del cur; return cores
def tt_L(cores):
    left = cores[0].reshape(cores[0].shape[1], -1)
    for c in cores[1:]: left = (left @ c.reshape(c.shape[0], -1)).reshape(-1, c.shape[2])
    return left                                                  # (NV, M), orthonormal columns
def fit_pca(X, m):
    w, U = torch.linalg.eigh((X @ X.T).double()); w, U = w.flip(0)[:m], U.flip(1)[:, :m]
    return ((X.T.double() @ U) / w.clamp_min(1e-12).sqrt()).float()   # top right singular vectors, uncentred like TT-PCA
def decode_t(L, C):                                              # (n,M) -> (n,D,D,D) int8 grids
    lg = (C @ L.T).reshape(len(C), *[2] * (3 * B), K).permute(*INVP).reshape(len(C), D, D, D, K)
    return lg.argmax(-1).to(torch.int8)
def decode_np(L, C, bs=100):
    C = torch.as_tensor(C, device=dev, dtype=torch.float32)
    return np.concatenate([decode_t(L, C[i:i+bs]).cpu().numpy() for i in range(0, len(C), bs)])
iou = lambda a, b: ((a == AIR) & (b == AIR)).sum() / max(1, ((a == AIR) | (b == AIR)).sum())
def share(fin, raw): return (fin != raw).sum() / max(1, (fin == AIR).sum())
routes = [rebuild(waypoints(shortest_path(g, s, t)))[0] for g, s, t in test]

# ---------------- B: TT vs PCA at equal storage ----------------
if "B" in PARTS:
    rows = []
    def evalB(name, L, storage, n=200):
        C = Xt[:n] @ L; R_ = decode_np(L, C); out = []
        for r, (g, s, t), p in zip(R_, test[:n], routes[:n]):
            lk = lock(r, p); out.append((playable(r, s, t), iou(r, g), share(lk, r), iou(lk, g)))
        o = np.array(out, float).mean(0)
        row = dict(name=name, storage_M=storage / 1e6, cols=L.shape[1], raw_playable=o[0], open_iou=o[1], lock_share=o[2], locked_iou=o[3])
        rows.append(row); log("B", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    for R in [32, 64, 128, 256, 512, 1024]:
        cores = fit_tt(Xb, [8, min(64, R), min(512, R), R, R, 128]); L = tt_L(cores)
        evalB(f"TT R={R}", L, sum(c.numel() for c in cores)); del L, cores; torch.cuda.empty_cache()
    for m in [1, 2, 4, 8, 16, 32, 64, 128]:
        L = fit_pca(Xb, m); evalB(f"PCA m={m}", L, L.numel()); del L
    RES["B"] = rows; save()

# ---------------- shared pilot basis (TT R=1024, first 128 coefficients as tokens) ----------------
coresF = fit_tt(Xb, [8, 64, 512, 1024, 1024, 1024]); LF = tt_L(coresF); del coresF; torch.cuda.empty_cache()
Cb = (Xb @ LF).cpu().numpy(); lo, hi = np.percentile(Cb, 0.5, 0), np.percentile(Cb, 99.5, 0)
quantz = lambda C, M: np.clip(np.round((C[:, :M] - lo[:M]) / (hi[:M] - lo[:M]) * 15), 0, 15)
dequant = lambda Q, M: lo[:M] + Q / 15 * (hi[:M] - lo[:M])
LFn = LF.cpu().numpy().astype(np.float64); IDX = from_qtt(np.arange(NV).reshape(shape))
lg_s = (torch.tensor(Cb[:50], device=dev) @ LF.T).reshape(50, -1, K).sort(-1).values
DELTA = 0.05 * float((lg_s[..., -1] - lg_s[..., -2]).median()); log("delta", DELTA)

def requirements(path):
    req = {}
    for i, (z, y, x) in enumerate(path):
        req[(z, y, x)] = AIR; req[(z + 1, y, x)] = AIR
        if i + 1 < len(path) and path[i + 1][0] > z: req[(z + 2, y, x)] = AIR
    for i, (z, y, x) in enumerate(path):
        if (z - 1, y, x) not in req: req[(z - 1, y, x)] = STAIR if (i > 0 and path[i - 1][0] < z) else SOLID
    return req

# ---------------- A: projection ----------------
def project(c0, path, M):
    req = requirements(path); A = []
    for (z, y, x), k in req.items():
        for j in range(K):
            if j != k: A.append(LFn[IDX[z, y, x, k], :M] - LFn[IDX[z, y, x, j], :M])
    A = np.array(A); m = len(A); t = time.time()
    P = sp.identity(M, format="csc"); q = -c0
    pr = osqp.OSQP(); pr.setup(P, q, sp.csc_matrix(A), np.full(m, DELTA), np.full(m, np.inf), verbose=False, eps_abs=1e-7, eps_rel=1e-7, max_iter=20000, polishing=True)
    r = pr.solve(); st = str(r.info.status).lower(); feas = "solved" in st and "inaccurate" not in st
    if feas: c = r.x
    else:                                                         # soft: min ||c-c0||^2 + 100 sum(slack)
        P2 = sp.block_diag([sp.identity(M), sp.csc_matrix((m, m))], format="csc"); q2 = np.concatenate([-c0, np.full(m, 100.0)])
        A2 = sp.vstack([sp.hstack([sp.csc_matrix(A), sp.identity(m)]), sp.hstack([sp.csc_matrix((m, M)), sp.identity(m)])], format="csc")
        l2 = np.concatenate([np.full(m, DELTA), np.zeros(m)]); pr = osqp.OSQP(); pr.setup(P2, q2, A2, l2, np.full(2 * m, np.inf), verbose=False, max_iter=20000)
        c = pr.solve().x[:M]
    return c, feas, m, 1000 * (time.time() - t), req
if "A" in PARTS:
    rng = np.random.default_rng(5); out = {}
    for M in [128, 256, 1024]:
        L_M = LF[:, :M]
        for cond in ["own", "random"]:
            recs = []
            for i in range(100):
                g, s, t = test[i]; path = routes[i]; j = i if cond == "own" else int(rng.integers(0, 2000))
                src = (Xt[i:i+1] @ LF).cpu().numpy() if cond == "own" else Cb[j:j+1]
                c0 = dequant(quantz(src, M), M)[0]
                raw = decode_np(L_M, c0[None].astype(np.float32))[0]
                lk = lock(raw, path); ok_l = playable(lk, *path[0:1], path[-1]) if False else playable(lk, path[0], path[-1])
                c, feas, m, ms, req = project(c0, path, M)
                pj = decode_np(L_M, c[None].astype(np.float32))[0]; fin = lock(pj, path)
                tube = np.zeros((D, D, D), bool)
                for (z, y, x) in req: tube[z, y, x] = True
                outside = ~binary_dilation(tube, np.ones((3, 3, 3), bool))
                recs.append(dict(feasible=feas, rows=m, ms=ms, raw_playable=playable(raw, path[0], path[-1]),
                                 lock_share=share(lk, raw), proj_total_share=share(fin, raw),
                                 ripple=((pj != raw) & outside).sum() / max(1, (raw == AIR).sum()),
                                 residual_share=share(fin, pj), zero_carve=bool((fin == pj).all() and playable(pj, path[0], path[-1])),
                                 token_shift=float(np.linalg.norm(c - c0) / max(1e-9, np.linalg.norm(c0))),
                                 iou_lock=iou(lk, g), iou_proj=iou(fin, g), final_playable=playable(fin, path[0], path[-1])))
            agg = {k: float(np.mean([r[k] for r in recs])) for k in recs[0]}
            out[f"M{M}_{cond}"] = agg; log("A", M, cond, {k: round(v, 4) for k, v in agg.items()})
    RES["A"] = out; save()

# ---------------- C: transformer + best-of-N ----------------
if "C" in PARTS:
    M, NW, NL = 128, 21, 16; LM = LF[:, :M].contiguous()
    gc = f"{OUT}/gen10k.pkl"
    if os.path.exists(gc): SK, C = pickle.load(open(gc, "rb"))
    else:
        gen = sample(10000, 7); log("10k levels sampled")
        def skel_tokens(g, s, t):
            w = waypoints(shortest_path(g, s, t))[:NW]; tok = [v for p in w for v in p]; return tok + [D] * (3 * NW - len(tok))
        SK = np.array([skel_tokens(g, s, t) for g, s, t in gen])
        C = np.concatenate([(qtt([g for g, _, _ in gen[i:i+500]]) @ LF).cpu().numpy()[:, :M] for i in range(0, 10000, 500)])
        del gen; pickle.dump((SK, C), open(gc, "wb"))
    log("skeletons + codes ready")
    PAD, SEP = D, D + 1; OFF = D + 2; V = OFF + NL
    seq = np.concatenate([SK, np.full((len(SK), 1), SEP), quantz(C, M).astype(np.int64) + OFF], 1); Lseq = seq.shape[1]
    class Block(nn.Module):
        def __init__(s, d, h):
            super().__init__(); s.h = h; s.l1, s.l2 = nn.LayerNorm(d), nn.LayerNorm(d); s.qkv, s.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
            s.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        def forward(s, x):
            B_, T, C_ = x.shape; q, k, v = s.qkv(s.l1(x)).split(C_, 2)
            q, k, v = [t.view(B_, T, s.h, C_ // s.h).transpose(1, 2) for t in (q, k, v)]
            x = x + s.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B_, T, C_)); return x + s.mlp(s.l2(x))
    class Net(nn.Module):
        def __init__(s, d=128, h=4, n=4):
            super().__init__(); s.tok, s.pos = nn.Embedding(V + 1, d), nn.Embedding(Lseq + 1, d)
            s.blocks = nn.ModuleList([Block(d, h) for _ in range(n)]); s.ln, s.out = nn.LayerNorm(d), nn.Linear(d, V)
        def forward(s, x):
            h = s.tok(x) + s.pos(torch.arange(x.shape[1], device=x.device))
            for b in s.blocks: h = b(h)
            return s.out(s.ln(h))
    data = torch.tensor(np.concatenate([np.full((len(seq), 1), V), seq], 1), dtype=torch.long, device=dev)
    ntr = int(0.95 * len(data)); dtr = data[:ntr]
    torch.manual_seed(0); model = Net().to(dev); opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 100))

    @torch.no_grad()
    def gen_kv(n, prefix=None, T=1.0):
        model.eval(); caches = [None] * len(model.blocks)
        x = torch.full((n, 1), V, dtype=torch.long, device=dev); padded = torch.zeros(n, dtype=torch.bool, device=dev)
        for i in range(Lseq):
            h = model.tok(x[:, -1:]) + model.pos(torch.tensor([i], device=dev))
            for li, blk in enumerate(model.blocks):
                B_, _, C_ = h.shape; q, k, v = blk.qkv(blk.l1(h)).split(C_, 2)
                q, k, v = [t.view(B_, 1, blk.h, C_ // blk.h).transpose(1, 2) for t in (q, k, v)]
                if caches[li] is not None: k = torch.cat([caches[li][0], k], 2); v = torch.cat([caches[li][1], v], 2)
                caches[li] = (k, v); y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B_, 1, C_)
                h = h + blk.o(y); h = h + blk.mlp(blk.l2(h))
            if prefix is not None and i < prefix.shape[1]: nxt = prefix[:, i:i+1]
            else:
                lg = model.out(model.ln(h))[:, -1] / T
                if i < 3 * NW:
                    lg[:, SEP:] = -1e9
                    if i < 6: lg[:, PAD] = -1e9
                    if i % 3: lg[:, PAD] = -1e9
                    lg[padded, :PAD] = -1e9
                elif i == 3 * NW: lg[:, :] = -1e9; lg[:, SEP] = 0
                else: lg[:, :OFF] = -1e9
                nxt = torch.multinomial(F.softmax(lg, -1), 1)
            x = torch.cat([x, nxt], 1)
            if i < 3 * NW: padded |= nxt[:, 0] == PAD
        return x[:, 1:]

    def tube_index(path):
        req = requirements(path); zz, yy, xx, kk = zip(*[(z, y, x, k) for (z, y, x), k in req.items()])
        return [torch.tensor(a, device=dev) for a in (zz, yy, xx, kk)]
    def evaluate(tag, NR=200, NS=(1, 4, 16, 64)):
        torch.manual_seed(123); G = gen_kv(NR); rng = np.random.default_rng(9)
        Qtr = torch.tensor(quantz(C[:2000], M), device=dev, dtype=torch.float32)
        res = {f"model_N{n}": [] for n in NS}; res.update({f"random_N{n}": [] for n in NS})
        for r in range(NR):
            row = G[r].cpu().numpy(); w = [tuple(int(v) for v in row[3*i:3*i+3]) for i in range(NW) if row[3*i] != PAD]
            path, _ = rebuild(w); s, t = path[0], path[-1]; s, t, _ = separate(s, t)
            zz, yy, xx, kk = tube_index(path)
            pref = G[r:r+1, :3 * NW + 1].repeat(max(NS), 1)
            Gd = gen_kv(max(NS), prefix=pref)[:, 3 * NW + 1:] - OFF
            cand = {"model": Gd.float(), "random": Qtr[torch.tensor(rng.integers(0, 2000, max(NS)), device=dev)]}
            for kind, Q in cand.items():
                Cd = torch.tensor(lo[:M], device=dev) + Q / 15 * torch.tensor(hi[:M] - lo[:M], device=dev)
                grids = decode_t(LM, Cd.float()); viol = (grids[:, zz, yy, xx] != kk.to(torch.int8)).sum(1).cpu().numpy()
                for n in NS:
                    b = int(np.argmin(viol[:n])); raw = grids[b].cpu().numpy(); fin = lock(raw, path)
                    ok = playable(fin, s, t); rep = False
                    if not ok: fin = repair(raw, s, t); ok = playable(fin, s, t); rep = True
                    res[f"{kind}_N{n}"].append((share(fin, raw), playable(raw, s, t), rep, ok, viol[b]))
        agg = {k: dict(share=float(np.mean([x[0] for x in v])), raw_playable=float(np.mean([x[1] for x in v])),
                       repair=float(np.mean([x[2] for x in v])), final_playable=float(np.mean([x[3] for x in v])),
                       tube_violations=float(np.mean([x[4] for x in v]))) for k, v in res.items()}
        RES.setdefault("C", {})[tag] = agg; save(); log("C", tag, json.dumps(agg))
    step = 0; t1 = time.time()
    for target in [3274, 10000]:
        while step < target:
            model.train(); b = dtr[torch.randint(0, ntr, (32,), device=dev)]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(b[:, :-1]).reshape(-1, V).float(), b[:, 1:].reshape(-1))
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); step += 1
            if step % 1000 == 0: log(f"  step {step} loss {loss.item():.3f}")
        log(f"trained to {step} steps in {time.time()-t1:.0f}s total"); evaluate(f"steps{step}")
    # GPU timing
    torch.cuda.synchronize(); t = time.time(); G = gen_kv(500); torch.cuda.synchronize(); tb = time.time() - t
    t = time.time(); _ = decode_t(LM, (torch.tensor(lo[:M], device=dev) + (G[:, 3*NW+1:] - OFF).float() / 15 * torch.tensor(hi[:M] - lo[:M], device=dev)).float()); torch.cuda.synchronize(); td = time.time() - t
    lat = []
    for _ in range(20):
        torch.cuda.synchronize(); t = time.time(); gen_kv(1); torch.cuda.synchronize(); lat.append(time.time() - t)
    RES["timing_gpu"] = dict(tokens_ms_per_level_batch500=1000 * tb / 500, decode_ms_per_level_batch500=1000 * td / 500,
                             tokens_ms_single_level_median=1000 * float(np.median(lat)), gpu=torch.cuda.get_device_name(0)); save(); log("timing", RES["timing_gpu"])
log("ALL DONE")
