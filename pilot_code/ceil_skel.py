import pickle, time, numpy as np
from skel import *
d = pickle.load(open("stage1_32.pkl", "rb")); L, test = d["L"], d["test"]; shape = tuple([8] * B + [K])
dec = lambda c: from_qtt((L @ c.astype(np.float32)).reshape(shape)).argmax(-1).astype(np.int8)
tr = sample(3000, 21)
Ctr = np.concatenate([np.stack([to_qtt(g) for g, _, _ in tr[i:i+500]]).reshape(-1, L.shape[0]) @ L for i in range(0, 3000, 500)])
lo, hi = np.percentile(Ctr, 0.5, 0), np.percentile(Ctr, 99.5, 0)
nw = []; ok_rb = 0
for g, s, t in tr[:500]:
    p = shortest_path(g, s, t); w = waypoints(p); nw.append(len(w))
    rp, ex = rebuild(w); ok_rb += (rp == p)
print("waypoints per level: mean", np.mean(nw), "p95", np.percentile(nw, 95), "max", max(nw), "| rebuild exact", ok_rb / 500)
for M in [64, 128, 256, 1024]:
    pl = pl_lock = 0; ch = []; oiou = []
    for g, s, t in test[:200]:
        c = to_qtt(g).reshape(-1) @ L; q = np.clip(np.round((c - lo) / (hi - lo) * 15), 0, 15); c = lo + q / 15 * (hi - lo); c[M:] = 0
        r = dec(c); pl += playable(r, s, t)
        p = shortest_path(g, s, t); r2 = lock(r, rebuild(waypoints(p))[0]); pl_lock += playable(r2, s, t)
        ch.append((r2 != r).sum() / max(1, (r2 == AIR).sum())); a, b = r2 == AIR, g == AIR; oiou.append((a & b).sum() / (a | b).sum())
    print(f"M={M:4d}: playable raw {pl/200:.1%} | after lock {pl_lock/200:.1%} | lock changed {np.mean(ch):.1%} of open cubes | open-space IoU vs real {np.mean(oiou):.3f}", flush=True)
