"""Full 32^3 pilot: naive per-world QTT tokens vs shared-basis QTT tokens, then a small GPT."""
import os, sys, time, pickle, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
os.environ["DSIZE"] = "32"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from sklearn.cluster import MiniBatchKMeans
torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(2)
DIR = os.path.dirname(os.path.abspath(__file__)); T0 = time.time()
shape = tuple([8] * B + [K])
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)

NB, NG, NT = 2000, 10000, 300
basis_set, test = sample(NB, 1), sample(NT, 2)
log(f"data: {NB} basis + {NT} held-out playable {D}^3 dungeons")

def evaluate(name, recs):
    acc = oacc = play = 0
    for r, (g, s, t) in zip(recs, test):
        acc += (r == g).mean(); m = g != SOLID; oacc += (r[m] == g[m]).mean(); play += playable(r, s, t)
    n = len(test); res = (acc / n, oacc / n, play / n)
    log(f"  {name:44s} voxel acc={res[0]:.4f} open acc={res[1]:.4f} playable={res[2]:6.1%}"); return res
R_ = {}

# ---------- naive: per-world canonical TT, per-site k-means ----------
def tt_svd_canon(t, rmax):
    dims, cores, r, cur = t.shape, [], 1, t
    for d in dims[:-1]:
        cur = cur.reshape(r * d, -1); U, S, Vt = np.linalg.svd(cur, full_matrices=False)
        k = min(rmax, int((S > 1e-6).sum()) or 1); U, S, Vt = U[:, :k], S[:k], Vt[:k]
        sg = np.sign(U[np.abs(U).argmax(0), np.arange(k)]); sg[sg == 0] = 1; U, Vt = U * sg, Vt * sg[:, None]
        cores.append(U.reshape(r, d, k)); cur = S[:, None] * Vt; r = k
    cores.append(cur.reshape(r, dims[-1], 1)); return cores
def contract(cores):
    out = cores[0].reshape(cores[0].shape[1], -1)
    for c in cores[1:]: out = (out @ c.reshape(c.shape[0], -1)).reshape(-1, c.shape[2])
    return out.reshape([c.shape[1] for c in cores])
RN = 16
ctr = [tt_svd_canon(to_qtt(g), RN) for g, _, _ in basis_set[:1000]]
cte = [tt_svd_canon(to_qtt(g), RN) for g, _, _ in test]
R_["naive_exact"] = evaluate(f"per-world QTT rank {RN}, no tokens", [from_qtt(contract(c)).argmax(-1) for c in cte])
ns = len(ctr[0]); shp = [(RN if s else 1, RN if s < ns - 1 else 1) for s in range(ns)]
def slices(c, s):
    c = c[s]; o = np.zeros((c.shape[1], *shp[s]), np.float32); o[:, :c.shape[0], :c.shape[2]] = c.transpose(1, 0, 2); return o.reshape(c.shape[1], -1)
km = [MiniBatchKMeans(512, batch_size=4096, n_init=1, random_state=0).fit(np.concatenate([slices(c, s) for c in ctr]).astype(np.float64)) for s in range(ns)]
def naive_rec(c):
    q = [km[s].cluster_centers_[km[s].predict(slices(c, s).astype(np.float64))].reshape(-1, *shp[s]).transpose(1, 0, 2) for s in range(ns)]
    return from_qtt(contract(q)).argmax(-1)
NTOK_NAIVE = sum(c.shape[1] for c in ctr[0]) + 6
R_["naive_tok"] = evaluate(f"per-world QTT rank {RN}, {NTOK_NAIVE} tokens", [naive_rec(c) for c in cte])
del ctr

# ---------- shared basis ----------
def shared_tt(X, ranks):
    N = X.shape[0]; dims = X.shape[1:]
    cur = np.ascontiguousarray(np.moveaxis(X, 0, -1)).reshape(dims[0], -1); cores, r = [], 1
    for d, rk in zip(dims, ranks):
        cur = cur.reshape(r * d, -1)
        w, U = np.linalg.eigh((cur @ cur.T).astype(np.float64))
        U = U[:, ::-1][:, :min(rk, U.shape[0])].astype(np.float32)
        cores.append(U.reshape(r, d, -1)); cur = U.T @ cur; r = U.shape[1]
    return cores
def basis_L(cores):
    left = contract(cores + [np.eye(cores[-1].shape[2], dtype=np.float32)[:, :, None]])
    return left.reshape(-1, cores[-1].shape[2])
def encode(gs, L, bs=500):
    return np.concatenate([np.stack([to_qtt(g) for g in gs[i:i+bs]]).reshape(-1, L.shape[0]) @ L for i in range(0, len(gs), bs)])
decode = lambda L, c: from_qtt((L @ c.astype(np.float32)).reshape(shape)).argmax(-1).astype(np.int8)

Xb = np.stack([to_qtt(g) for g, _, _ in basis_set]); log("basis tensor", Xb.shape, f"{Xb.nbytes/1e9:.2f} GB")
Ls = {}
for R in [256, 512, 1024]:
    cores = shared_tt(Xb, [8, 64, 512, R, R, R]); L = basis_L(cores); Ls[R] = L
    Cte = encode([g for g, _, _ in test], L)
    R_[f"shared_{R}"] = evaluate(f"shared basis, code {L.shape[1]}, no tokens", [decode(L, c) for c in Cte])
del Xb
RB = 512 if R_["shared_512"][2] >= 0.97 or R_["shared_1024"][2] - R_["shared_512"][2] < 0.02 else 1024
L = Ls[RB]; del Ls; log("using code size", RB)

gen = sample(NG, 7); log(f"{NG} GPT training dungeons sampled")
C = encode([g for g, _, _ in gen], L); Cte = encode([g for g, _, _ in test], L); log("encoded")
def rvq_fit(C, S, k=256):
    res, books = C.astype(np.float64).copy(), []
    for s in range(S):
        b = MiniBatchKMeans(k, batch_size=4096, n_init=1, random_state=s).fit(res); books.append(b); res -= b.cluster_centers_[b.predict(res)]
    return books
def rvq_enc(books, C):
    res, T = C.astype(np.float64).copy(), []
    for b in books: t = b.predict(res); T.append(t); res -= b.cluster_centers_[t]
    return np.stack(T, 1)
def rvq_dec(books, T, n=None): return sum(b.cluster_centers_[T[:, i]] for i, b in enumerate(books[:n]))
books = rvq_fit(C, 32); Tte = rvq_enc(books, Cte)
for S in [8, 16, 24, 32]:
    R_[f"rvq_{S}"] = evaluate(f"shared {RB} -> {S} RVQ tokens (+6 start/goal)", [decode(L, c) for c in rvq_dec(books, Tte[:, :S], S)])
S = 16; books = books[:S]
pickle.dump(dict(L=L, books=books, test=test, basis=basis_set[:20], R=R_, RB=RB, NTOK_NAIVE=NTOK_NAIVE), open(f"{DIR}/stage1_32.pkl", "wb"))

# ---------- GPT ----------
Tq = rvq_enc(books, C); coords = np.array([[*s, *t] for _, s, t in gen]); NC, NV = D, 256
seq = np.concatenate([coords, Tq + NC], 1); V, Lseq = NC + NV, seq.shape[1]
class GPT(nn.Module):
    def __init__(s, d=128, h=4, n=4):
        super().__init__(); s.tok, s.pos = nn.Embedding(V + 1, d), nn.Embedding(Lseq + 1, d)
        layer = nn.TransformerEncoderLayer(d, h, 4 * d, 0.1, batch_first=True, norm_first=True)
        s.tf, s.ln, s.out = nn.TransformerEncoder(layer, n), nn.LayerNorm(d), nn.Linear(d, V)
    def forward(s, x):
        T = x.shape[1]; mask = nn.Transformer.generate_square_subsequent_mask(T)
        return s.out(s.ln(s.tf(s.tok(x) + s.pos(torch.arange(T)), mask=mask, is_causal=True)))
data = torch.tensor(np.concatenate([np.full((len(seq), 1), V), seq], 1), dtype=torch.long)
ntr = int(0.95 * len(data)); dtr, dva = data[:ntr], data[ntr:]
model = GPT(); opt = torch.optim.AdamW(model.parameters(), 3e-4, weight_decay=0.05)
npar = sum(p.numel() for p in model.parameters()); log(f"GPT {npar/1e6:.2f}M params, seq len {Lseq}")
t1 = time.time()
for step in range(2501):
    model.train(); b = dtr[torch.randint(0, ntr, (64,))]
    loss = F.cross_entropy(model(b[:, :-1]).reshape(-1, V), b[:, 1:].reshape(-1)); opt.zero_grad(); loss.backward(); opt.step()
    if step % 500 == 0:
        model.eval()
        with torch.no_grad(): vl = F.cross_entropy(model(dva[:, :-1]).reshape(-1, V), dva[:, 1:].reshape(-1))
        log(f"  step {step} train {loss.item():.3f} val {vl.item():.3f}")
train_min = (time.time() - t1) / 60
@torch.no_grad()
def generate(n):
    model.eval(); x = torch.full((n, 1), V, dtype=torch.long)
    for i in range(Lseq):
        lg = model(x)[:, -1]
        if i < 6: lg[:, NC:] = -1e9
        else: lg[:, :NC] = -1e9
        x = torch.cat([x, torch.multinomial(F.softmax(lg, -1), 1)], 1)
    return x[:, 1:].numpy()
t1 = time.time(); G = generate(1000); gen_s = time.time() - t1
t1 = time.time(); grids = [decode(L, c) for c in rvq_dec(books, G[:, 6:] - NC)]; unpack_s = time.time() - t1
SG = [(tuple(r[:3]), tuple(r[3:6])) for r in G]
ok = np.array([playable(g, s, t) for g, (s, t) in zip(grids, SG)])
def snap(g, p):
    W = np.argwhere([[[walkable(g, z, y, x) for x in range(D)] for y in range(D)] for z in range(D)])
    if len(W) == 0: return p
    return tuple(W[((W - np.array(p)) ** 2).sum(1).argmin()])
snapped = [(snap(g, s), snap(g, t)) for g, (s, t) in zip(grids, SG)]
ok_snap = np.array([playable(g, s, t) for g, (s, t) in zip(grids, snapped)])
diff_floor = np.array([abs(s[0] - t[0]) >= H // 2 for s, t in snapped])
reason = np.array([0 if k else (1 if not (walkable(g, *s) and walkable(g, *t)) else 2) for g, (s, t), k in zip(grids, SG, ok)])
trainset = {tuple(r) for r in seq}; dup = np.mean([tuple(r) in trainset for r in G])
ref = np.stack([g for g, _, _ in gen[:3000]]).reshape(3000, -1)
nn_d = lambda GG: np.array([(x != ref).mean(1).min() for x in np.stack(GG).reshape(len(GG), -1)])
gp = [g for g, k in zip(grids, ok_snap) if k]
d_gen, d_test = nn_d(gp[:300]).mean(), nn_d([g for g, _, _ in test]).mean()
P = np.stack(gp[:200]).reshape(len(gp[:200]), -1); div = np.mean([(P[i] != P[j]).mean() for i in range(len(P)) for j in range(i + 1, len(P))])
out = dict(npar=npar, train_min=train_min, gen_s=gen_s, unpack_s=unpack_s, play=ok.mean(), play_snap=ok_snap.mean(),
           snap_diff_floor=(ok_snap & diff_floor).mean(), off_floor=(reason == 1).mean(), disconnected=(reason == 2).mean(),
           dup=dup, d_gen=d_gen, d_test=d_test, div=div, best4=1 - (1 - ok_snap.mean()) ** 4)
log("RESULTS", {k: (round(float(v), 4) if not isinstance(v, int) else v) for k, v in out.items()})
pickle.dump(dict(G=G, ok=ok, ok_snap=ok_snap, snapped=snapped[:60], grids=grids[:60], out=out, R=R_, RB=RB), open(f"{DIR}/stage2_32.pkl", "wb"))
log("done")
