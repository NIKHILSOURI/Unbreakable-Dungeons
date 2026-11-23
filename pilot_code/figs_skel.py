import os, sys, pickle, numpy as np
os.environ["DSIZE"] = "32"; SIM = "/tmp/claude-0/-home-claude/c4df283a-6f7e-5a36-b170-75e4292d5fee/scratchpad/sim32"
OUT = "/tmp/claude-0/-home-claude/c4df283a-6f7e-5a36-b170-75e4292d5fee/scratchpad/doc/img"
sys.path.insert(0, SIM); os.chdir(SIM)
from skel import *
src = open(os.path.join(os.path.dirname(OUT), "figs32.py")).read()
exec(src[src.index("import matplotlib"):src.index("st1 = pickle.load")].replace("import os; os.makedirs(OUT, exist_ok=True)", ""))
d = pickle.load(open("stage1_32.pkl", "rb")); L = d["L"]; shape = tuple([8] * B + [K])
dec = lambda c: from_qtt((L @ c.astype(np.float32)).reshape(shape)).argmax(-1).astype(np.int8)
M, NW, NL = 128, 21, 16; PAD = D; OFF = D + 2
gen = sample(10000, 7)
C = np.concatenate([np.stack([to_qtt(g) for g, _, _ in gen[i:i+500]]).reshape(-1, L.shape[0]) @ L for i in range(0, len(gen), 500)])
lo, hi = np.percentile(C, 0.5, 0)[:M], np.percentile(C, 99.5, 0)[:M]
unq = lambda Q: np.concatenate([lo + Q / (NL - 1) * (hi - lo), np.zeros(L.shape[1] - M)])
G = np.load("G_skel.npy"); st = pickle.load(open("stage3_skel.pkl", "rb"))
def parts(r):
    w = [tuple(int(v) for v in r[3*i:3*i+3]) for i in range(NW) if r[3*i] != PAD]; path, _ = rebuild(w)
    raw = dec(unq(r[3*NW+1:] - OFF)); return path, raw, lock(raw, path), lock(np.full((D, D, D), SOLID, np.int8), path)
# pick examples with a long, two-floor path
idx = [i for i in range(len(G)) if st["res"][i]["floors"] and st["res"][i]["play"] and not st["res"][i]["repaired"]]
idx = sorted(idx[:40], key=lambda i: -st["res"][i]["open"])
i0 = idx[0]; path, raw, fin, sk = parts(G[i0]); s, t = path[0], path[-1]
render(sk, s, t, f"{OUT}/sk_1.png"); render(raw, s, t, f"{OUT}/sk_2.png"); render(fin, s, t, f"{OUT}/sk_3.png")
print("pipeline example", i0, "changed", int((fin != raw).sum()), "open", int((fin == AIR).sum()))
for k, i in enumerate(idx[1:5]):
    path, raw, fin, sk = parts(G[i]); render(fin, path[0], path[-1], f"{OUT}/gen_{k}.png")
path, raw, fin, sk = parts(G[idx[5]]); render(fin, path[0], path[-1], f"{OUT}/cover_gen.png", size=4.6)
from PIL import Image; import glob
for f in [f"{OUT}/sk_{j}.png" for j in (1, 2, 3)] + [f"{OUT}/gen_{k}.png" for k in range(4)] + [f"{OUT}/cover_gen.png"]:
    im = Image.open(f); bb = im.getchannel("A").getbbox(); p = 24
    im.crop((max(0, bb[0]-p), max(0, bb[1]-p), min(im.width, bb[2]+p), min(im.height, bb[3]+p))).save(f)
print("done")
