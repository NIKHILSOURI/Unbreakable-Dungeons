exec(open("blocktok.py").read().split("res = {}")[0])
res = {}
exec("def eval_tok" + open("blocktok.py").read().split("def eval_tok")[1].split("for C in")[0])
cores = shared_tt_w(Xu, cnt.astype(np.float32), [8, 64, 128, 128]); L = contract(cores).reshape(-1, cores[-1].shape[2])
order = np.argsort(-cnt)
Bte = np.concatenate([blocks(g) for g, _, _ in test]).reshape(-1, P**3)
seen = {r.tobytes() for r in u}
log("held-out blocks already in train dictionary:", round(float(np.mean([r.tobytes() in seen for r in Bte])), 4))
from sklearn.neighbors import NearestNeighbors
for V in [4096, 16384, len(u)]:
    dic = u[order[:V]]; Zd = qtt_b(dic.reshape(-1, P, P, P)) @ L
    nnb = NearestNeighbors(n_neighbors=1).fit(Zd); lut = {r.tobytes(): i for i, r in enumerate(dic)}
    def ed(bl, dic=dic, nnb=nnb, lut=lut):
        f = bl.reshape(len(bl), -1); idx = np.array([lut.get(r.tobytes(), -1) for r in f]); miss = idx < 0
        if miss.any(): idx[miss] = nnb.kneighbors(qtt_b(bl[miss]) @ L, return_distance=False)[:, 0]
        return dic[idx].reshape(-1, P, P, P)
    eval_tok(f"real-block dictionary {V}, 64 tokens", ed)
pickle.dump(dict(u=u, cnt=cnt, order=order, L=L, res=res), open("blockdict.pkl", "wb"))
