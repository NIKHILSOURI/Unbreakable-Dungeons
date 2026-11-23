import os, sys, time, pickle, numpy as np
os.environ["DSIZE"] = "32"; sys.path.insert(0, "."); from common import *
d = pickle.load(open("stage1_32.pkl", "rb")); L, test = d["L"], d["test"]; shape = tuple([8] * B + [K])
enc = lambda gs: np.concatenate([np.stack([to_qtt(g) for g in gs[i:i+500]]).reshape(-1, L.shape[0]) @ L for i in range(0, len(gs), 500)])
dec = lambda c: from_qtt((L @ c.astype(np.float32)).reshape(shape)).argmax(-1)
tr = sample(3000, 21); Ctr = enc([g for g, _, _ in tr]); Cte = enc([g for g, _, _ in test])
print("variance share of first 64/256/512 coefficients:", [round(float((Ctr[:, :k]**2).sum() / (Ctr**2).sum()), 3) for k in (64, 256, 512)])
lo, hi = np.percentile(Ctr, 0.5, 0), np.percentile(Ctr, 99.5, 0)
def ev(Cq): return np.mean([playable(dec(c), s, t) for c, (_, s, t) in zip(Cq, test)])
for bits in [4, 6, 8]:
    n = 2**bits; q = np.clip(np.round((Cte - lo) / (hi - lo) * (n - 1)), 0, n - 1); Cq = lo + q / (n - 1) * (hi - lo)
    print(f"{bits}-bit scalar tokens, 1024 tokens: playable {ev(Cq):.1%}", flush=True)
