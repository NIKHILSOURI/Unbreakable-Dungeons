"""32^3: shared-basis QTT code (1024 coefficients) -> 4-bit tokens -> small GPT -> new dungeons -> validator."""
import os, sys, time, pickle, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
os.environ["DSIZE"] = "32"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(2)
T0 = time.time(); log = lambda *a: print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)
d = pickle.load(open("stage1_32.pkl", "rb")); L, test = d["L"], d["test"]; shape = tuple([8] * B + [K])
enc = lambda gs: np.concatenate([np.stack([to_qtt(g) for g in gs[i:i+500]]).reshape(-1, L.shape[0]) @ L for i in range(0, len(gs), 500)])
dec = lambda c: from_qtt((L @ c.astype(np.float32)).reshape(shape)).argmax(-1).astype(np.int8)
gen = sample(10000, 7); C = enc([g for g, _, _ in gen]); gen = [(None, s_, t_) if i >= 3000 else (g_, s_, t_) for i, (g_, s_, t_) in enumerate(gen)]; log("encoded 10000")
NL = 16; lo, hi = np.percentile(C, 0.5, 0), np.percentile(C, 99.5, 0)
quant = lambda C: np.clip(np.round((C - lo) / (hi - lo) * (NL - 1)), 0, NL - 1).astype(np.int64)
unq = lambda Q: lo + Q / (NL - 1) * (hi - lo)
Cte = enc([g for g, _, _ in test]); ceil = np.mean([playable(dec(c), s, t) for c, (_, s, t) in zip(unq(quant(Cte)), test)])
log(f"tokenizer ceiling (held-out, 1024 x 4-bit tokens): {ceil:.1%}")
NC = D; seq = np.concatenate([np.array([[*s, *t] for _, s, t in gen]), quant(C) + NC], 1); V, Lseq = NC + NL, seq.shape[1]
class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.h = h; s.l1, s.l2 = nn.LayerNorm(d), nn.LayerNorm(d); s.qkv, s.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        s.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(s, x):
        B_, T, C_ = x.shape; q, k, v = s.qkv(s.l1(x)).split(C_, 2)
        q, k, v = [t.view(B_, T, s.h, C_ // s.h).transpose(1, 2) for t in (q, k, v)]
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B_, T, C_)
        x = x + s.o(y); return x + s.mlp(s.l2(x))
class GPT(nn.Module):
    def __init__(s, d=128, h=4, n=4):
        super().__init__(); s.tok, s.pos = nn.Embedding(V + 1, d), nn.Embedding(Lseq + 1, d)
        s.blocks = nn.ModuleList([Block(d, h) for _ in range(n)]); s.ln, s.out = nn.LayerNorm(d), nn.Linear(d, V)
    def forward(s, x):
        h = s.tok(x) + s.pos(torch.arange(x.shape[1]))
        for blk in s.blocks: h = blk(h)
        return s.out(s.ln(h))
data = torch.tensor(np.concatenate([np.full((len(seq), 1), V), seq], 1), dtype=torch.long)
ntr = int(0.95 * len(data)); dtr, dva = data[:ntr], data[ntr:]
model = GPT(); opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=0.05)
npar = sum(p.numel() for p in model.parameters()); log(f"GPT {npar/1e6:.2f}M params, sequence {Lseq} tokens (vs {D**3} cubes)")
t1 = time.time(); step = 0; BUDGET = 25 * 60
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 100))
while time.time() - t1 < BUDGET:
    model.train(); b = dtr[torch.randint(0, ntr, (12,))]
    loss = F.cross_entropy(model(b[:, :-1]).reshape(-1, V), b[:, 1:].reshape(-1)); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if step % 200 == 0:
        model.eval()
        with torch.no_grad(): vl = F.cross_entropy(model(dva[:24, :-1]).reshape(-1, V), dva[:24, 1:].reshape(-1))
        log(f"  step {step} train {loss.item():.3f} val {vl.item():.3f}")
    step += 1
train_min = (time.time() - t1) / 60; torch.save(model.state_dict(), "gpt32.pt")
@torch.no_grad()
def generate(n):
    model.eval(); x = torch.full((n, 1), V, dtype=torch.long)
    for i in range(Lseq):
        lg = model(x)[:, -1]
        if i < 6: lg[:, NC:] = -1e9
        else: lg[:, :NC] = -1e9
        x = torch.cat([x, torch.multinomial(F.softmax(lg, -1), 1)], 1)
    return x[:, 1:].numpy()
NGEN = 200; t1 = time.time(); G = np.concatenate([generate(50) for _ in range(NGEN // 50)]); gen_s = time.time() - t1; log(f"generated {NGEN} in {gen_s:.0f}s")
grids = [dec(c) for c in unq(G[:, 6:] - NC)]; SG = [(tuple(r[:3]), tuple(r[3:6])) for r in G]
ok = np.array([playable(g, s, t) for g, (s, t) in zip(grids, SG)])
def snap(g, p):
    W = np.argwhere((g[1:-1] == AIR) & (g[2:] == AIR) & (g[:-2] != AIR)) + np.array([1, 0, 0])
    return p if len(W) == 0 else tuple(int(v) for v in W[((W - np.array(p)) ** 2).sum(1).argmin()])
snapped = [(snap(g, s), snap(g, t)) for g, (s, t) in zip(grids, SG)]
ok_snap = np.array([playable(g, s, t) for g, (s, t) in zip(grids, snapped)])
far = np.array([abs(s[0] - t[0]) >= H // 2 for s, t in snapped])
reason = np.array([0 if k else (1 if not (walkable(g, *s) and walkable(g, *t)) else 2) for g, (s, t), k in zip(grids, SG, ok)])
trainset = {r.tobytes() for r in seq}; dup = np.mean([r.tobytes() in trainset for r in G])
ref = np.stack([g for g, _, _ in gen[:3000]]).reshape(3000, -1)
nn_d = lambda GG: np.array([(x != ref).mean(1).min() for x in np.stack(GG).reshape(len(GG), -1)]) if len(GG) else np.array([np.nan])
gp = [g for g, k in zip(grids, ok_snap) if k]
P_ = np.stack(gp).reshape(len(gp), -1) if len(gp) > 1 else None
div = np.mean([(P_[i] != P_[j]).mean() for i in range(len(P_)) for j in range(i + 1, len(P_))]) if P_ is not None else np.nan
out = dict(ceil=ceil, npar=npar, steps=step, train_min=train_min, gen_s=gen_s, ngen=NGEN, play=ok.mean(), play_snap=ok_snap.mean(),
           snap_far=(ok_snap & far).mean(), off_floor=(reason == 1).mean(), disconnected=(reason == 2).mean(), dup=dup,
           d_gen=nn_d(gp[:200]).mean(), d_test=nn_d([g for g, _, _ in test[:200]]).mean(), div=div)
log("RESULTS", {k: round(float(v), 4) for k, v in out.items()})
pickle.dump(dict(G=G, ok=ok, ok_snap=ok_snap, snapped=snapped, grids=grids, out=out), open("stage2_32.pkl", "wb")); log("done")
