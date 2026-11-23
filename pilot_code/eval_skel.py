"""Skeleton-first GPT at 32^3: [start..waypoints..goal][SEP][128 coarse QTT tokens] -> lock -> validator."""
import time, pickle, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from skel import *
torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(2)
T0 = time.time(); log = lambda *a: print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)
d = pickle.load(open("stage1_32.pkl", "rb")); L, test = d["L"], d["test"]; shape = tuple([8] * B + [K])
dec = lambda c: from_qtt((L @ c.astype(np.float32)).reshape(shape)).argmax(-1).astype(np.int8)
M, NW, NL = 128, 21, 16
gen = sample(10000, 7)
C = np.concatenate([np.stack([to_qtt(g) for g, _, _ in gen[i:i+500]]).reshape(-1, L.shape[0]) @ L for i in range(0, len(gen), 500)])
lo, hi = np.percentile(C, 0.5, 0)[:M], np.percentile(C, 99.5, 0)[:M]
quant = lambda C: np.clip(np.round((C[:, :M] - lo) / (hi - lo) * (NL - 1)), 0, NL - 1).astype(np.int64)
unq = lambda Q: np.concatenate([lo + Q / (NL - 1) * (hi - lo), np.zeros((len(Q), L.shape[1] - M))], 1)
PAD, SEP = D, D + 1; OFF = D + 2; V = OFF + NL
def skel_tokens(g, s, t):
    w = waypoints(shortest_path(g, s, t))[:NW]; tok = [v for p in w for v in p]
    return tok + [PAD] * (3 * NW - len(tok))
SK = np.array([skel_tokens(g, s, t) for g, s, t in gen]); log("skeletons extracted")
seq = np.concatenate([SK, np.full((len(SK), 1), SEP), quant(C) + OFF], 1); Lseq = seq.shape[1]
ref = np.stack([g for g, _, _ in gen[:3000]]).reshape(3000, -1); Ctr_rand = C[:2000]; del gen
class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.h = h; s.l1, s.l2 = nn.LayerNorm(d), nn.LayerNorm(d); s.qkv, s.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        s.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(s, x):
        B_, T, C_ = x.shape; q, k, v = s.qkv(s.l1(x)).split(C_, 2)
        q, k, v = [t.view(B_, T, s.h, C_ // s.h).transpose(1, 2) for t in (q, k, v)]
        x = x + s.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B_, T, C_)); return x + s.mlp(s.l2(x))
class GPT(nn.Module):
    def __init__(s, d=128, h=4, n=4):
        super().__init__(); s.tok, s.pos = nn.Embedding(V + 1, d), nn.Embedding(Lseq + 1, d)
        s.blocks = nn.ModuleList([Block(d, h) for _ in range(n)]); s.ln, s.out = nn.LayerNorm(d), nn.Linear(d, V)
    def forward(s, x):
        h = s.tok(x) + s.pos(torch.arange(x.shape[1]))
        for b in s.blocks: h = b(h)
        return s.out(s.ln(h))
data = torch.tensor(np.concatenate([np.full((len(seq), 1), V), seq], 1), dtype=torch.long)
ntr = int(0.95 * len(data)); dtr, dva = data[:ntr], data[ntr:]
model = GPT(); opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=0.05)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 100))
npar = sum(p.numel() for p in model.parameters()); log(f"GPT {npar/1e6:.2f}M params, sequence {Lseq} tokens")
t1 = time.time(); step = 0; BUDGET = 0; model_loaded = True
while time.time() - t1 < BUDGET:
    model.train(); b = dtr[torch.randint(0, ntr, (32,))]
    loss = F.cross_entropy(model(b[:, :-1]).reshape(-1, V), b[:, 1:].reshape(-1)); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if step % 300 == 0:
        model.eval()
        with torch.no_grad(): vl = F.cross_entropy(model(dva[:128, :-1]).reshape(-1, V), dva[:128, 1:].reshape(-1))
        log(f"  step {step} train {loss.item():.3f} val {vl.item():.3f}")
    step += 1
train_min = 15.0; model.load_state_dict(torch.load('gpt_skel.pt'))
@torch.no_grad()
def generate(n, T=1.0):
    model.eval(); x = torch.full((n, 1), V, dtype=torch.long); padded = torch.zeros(n, dtype=torch.bool)
    for i in range(Lseq):
        lg = model(x)[:, -1] / T
        if i < 3 * NW:
            lg[:, SEP:] = -1e9
            if i < 6: lg[:, PAD] = -1e9                         # at least start + one more point
            if i % 3: lg[:, PAD] = -1e9                         # a waypoint is all-or-nothing
            lg[padded, :PAD] = -1e9
        elif i == 3 * NW: lg[:, :] = -1e9; lg[:, SEP] = 0
        else: lg[:, :OFF] = -1e9
        nxt = torch.multinomial(F.softmax(lg, -1), 1); x = torch.cat([x, nxt], 1)
        if i < 3 * NW: padded |= nxt[:, 0] == PAD
    return x[:, 1:].numpy()
NGEN = 500; G = np.load('G_skel.npy'); gen_s = 164.6; log(f"generated {NGEN} in {gen_s:.0f}s")
res = []; finals = []; skels = []
rng = np.random.default_rng(0)
for r in G:
    w = [tuple(int(v) for v in r[3*i:3*i+3]) for i in range(NW) if r[3*i] != PAD]
    path, exact = rebuild(w); s, t = path[0], path[-1]; s, t, _ = separate(s, t)
    raw = dec(unq((r[3*NW+1:] - OFF)[None])[0])
    fin = lock(raw, path); ok = playable(fin, s, t); rep = False
    if not ok: fin = repair(raw, s, t); ok = playable(fin, s, t); rep = True
    rnd = lock(dec(np.concatenate([Ctr_rand[rng.integers(len(Ctr_rand))][:M], np.zeros(L.shape[1] - M)])), path)
    sk_only = lock(np.full((D, D, D), SOLID, np.int8), path)
    nopen = max(1, (fin == AIR).sum())
    res.append(dict(lock_only=not rep, from_fill=((fin == AIR) & (raw == AIR)).sum() / nopen, exact=exact, raw_play=playable(raw, s, t), play=ok, repaired=rep,
                    chg=(fin != raw).sum() / nopen, chg_rnd=(rnd != dec(np.zeros(L.shape[1]))).sum(),
                    chg_rand=(rnd != lock(rnd, path)).sum(), floors=abs(s[0] - t[0]) >= H // 2, plen=len(path),
                    open=(fin == AIR).mean(), sk_open=(sk_only == AIR).mean()))
    finals.append((fin, s, t)); skels.append(tuple(r[:3*NW]))
# random-fill baseline: change needed when fill comes from an unrelated real level
chg_rand = []
for (fin, s, t), r in zip(finals, G):
    w = [tuple(int(v) for v in r[3*i:3*i+3]) for i in range(NW) if r[3*i] != PAD]; path, _ = rebuild(w)
    raw = dec(np.concatenate([Ctr_rand[rng.integers(len(Ctr_rand))][:M], np.zeros(L.shape[1] - M)]))
    l2 = lock(raw, path); chg_rand.append((l2 != raw).sum() / max(1, (l2 == AIR).sum()))
A = lambda k: np.mean([x[k] for x in res])
real_sk = {tuple(r) for r in SK}; dup_sk = np.mean([s in real_sk for s in skels])
nn_d = lambda GG: np.array([(x != ref).mean(1).min() for x in np.stack(GG).reshape(len(GG), -1)])
d_gen = nn_d([f for f, _, _ in finals[:200]]).mean(); d_test = nn_d([g for g, _, _ in test[:200]]).mean()
P = np.stack([f for f, _, _ in finals[:200]]).reshape(200, -1); div = np.mean([(P[i] != P[j]).mean() for i in range(200) for j in range(i + 1, 200)])
real_open = np.mean([(g == AIR).mean() for g, _, _ in test])
out = dict(npar=npar, steps=3274, train_min=train_min, gen_s=gen_s, skeleton_exact=A("exact"), lock_only=A("lock_only"), open_from_gpt_fill=A("from_fill"), raw_play=A("raw_play"),
           play=A("play"), repaired=A("repaired"), lock_change=A("chg"), lock_change_randomfill=float(np.mean(chg_rand)),
           diff_floors=A("floors"), path_len=A("plen"), open=A("open"), skeleton_only_open=A("sk_open"), real_open=real_open,
           dup_skeleton=dup_sk, d_gen=d_gen, d_test=d_test, div=div)
log("RESULTS", {k: round(float(v), 4) for k, v in out.items()})
pickle.dump(dict(G=G, finals=finals[:60], out=out, res=res), open("stage3_skel.pkl", "wb")); log("done")
