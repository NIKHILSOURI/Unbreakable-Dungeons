import os, sys, time, pickle, numpy as np
os.environ["DSIZE"] = "32"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from sklearn.cluster import MiniBatchKMeans
T0 = time.time(); log = lambda *a: print(f"[{time.time()-T0:5.0f}s]", *a, flush=True)
P = 8; b = 3; NBK = (D // P) ** 3                          # 64 blocks of 8^3
ORD = [a * b + i for i in range(b) for a in range(3)] + [3 * b]; INV_ = np.argsort(ORD)
def blocks(g):   # (32,32,32) -> (64, 8,8,8) block grid, block order z,y,x
    return g.reshape(D//P, P, D//P, P, D//P, P).transpose(0, 2, 4, 1, 3, 5).reshape(-1, P, P, P)
def unblocks(bl):
    return bl.reshape(D//P, D//P, D//P, P, P, P).transpose(0, 3, 1, 4, 2, 5).reshape(D, D, D)
def qtt_b(bl):   # (n,8,8,8) -> (n, 8,8,8,K) quantics one-hot
    oh = np.eye(K, dtype=np.float32)[bl]
    return oh.reshape(len(bl), *[2] * (3 * b), K).transpose([0] + [o + 1 for o in ORD]).reshape(len(bl), -1)
def unqtt_b(x):  # (n, 1536) -> (n,8,8,8,K)
    return x.reshape(len(x), *[2] * (3 * b), K).transpose([0] + [o + 1 for o in INV_]).reshape(len(x), P, P, P, K)
train, test = sample(6000, 11), sample(300, 2); log("sampled")
Btr = np.concatenate([blocks(g) for g, _, _ in train]); log("blocks", Btr.shape)
u, inv, cnt = np.unique(Btr.reshape(len(Btr), -1), axis=0, return_inverse=True, return_counts=True)
log("unique blocks", len(u), "of", len(Btr), "| all-solid share", round(float((Btr.reshape(len(Btr), -1) == SOLID).all(1).mean()), 3))
Xu = qtt_b(u.reshape(-1, P, P, P))
# shared tensor-train basis over blocks (sites: 8,8,8,class), learned once, weighted by frequency
def shared_tt_w(X, w, ranks):
    dims = [8, 8, 8, K]; N = len(X); cur = (X * np.sqrt(w)[:, None]).T.reshape(dims[0], -1); cores, r = [], 1
    for d, rk in zip(dims, ranks):
        cur = cur.reshape(r * d, -1); _, U = np.linalg.eigh((cur @ cur.T).astype(np.float64))
        U = U[:, ::-1][:, :min(rk, U.shape[0])].astype(np.float32); cores.append(U.reshape(r, d, -1)); cur = U.T @ cur; r = U.shape[1]
    return cores
def contract(cores):
    out = cores[0].reshape(cores[0].shape[1], -1)
    for c in cores[1:]: out = (out @ c.reshape(c.shape[0], -1)).reshape(-1, c.shape[2])
    return out
res = {}
def eval_tok(name, enc_dec):
    play = acc = oacc = 0
    for g, s, t in test:
        r = unblocks(enc_dec(blocks(g)))
        play += playable(r, s, t); acc += (r == g).mean(); m = g != SOLID; oacc += (r[m] == g[m]).mean()
    n = len(test); res[name] = (acc/n, oacc/n, play/n); log(f"  {name:40s} voxel {acc/n:.4f} open {oacc/n:.4f} playable {play/n:6.1%}")
for C in [64, 128]:
    cores = shared_tt_w(Xu, cnt.astype(np.float32), [8, 64, C, C]); L = contract(cores).reshape(-1, cores[-1].shape[2])   # (1536, C)
    Zu = Xu @ L
    eval_tok(f"block code {L.shape[1]}, no tokens", lambda bl: unqtt_b(qtt_b(bl) @ L @ L.T).argmax(-1))
    for KC in [1024, 4096]:
        km = MiniBatchKMeans(KC, batch_size=8192, n_init=1, random_state=0, max_iter=60).fit(Zu, sample_weight=cnt)
        cent = unqtt_b(km.cluster_centers_ @ L.T).argmax(-1)            # each token = one 8^3 block pattern
        eval_tok(f"block code {L.shape[1]}, {KC}-token dictionary, 64 tokens", lambda bl: cent[km.predict(qtt_b(bl) @ L)])
        pickle.dump(dict(L=L, cent=cent, km=km), open(f"block_c{C}_k{KC}.pkl", "wb"))
pickle.dump(res, open("block_res.pkl", "wb")); log("done")
