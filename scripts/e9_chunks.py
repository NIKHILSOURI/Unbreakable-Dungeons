"""E9 chunk training (spec 8.5): one model for standalone levels and endless chunks.
1. Chunk data (ugen/generator_chunk.py): train 20,000 / test 1,000, fixed seeds -> data/chunk_{train,test}.npz.
2. Sequences: chunks carry FACE (entrance face) and DEPTH (bin 0-3); standalone v2 levels use FACE_NONE, DEPTH_0.
   Detail tokens use the training TT basis and quantiser of the final model.
3. Fine-tune the final model (E3l seed 0) on an equal mix of chunk and standalone sequences.
With "long" as the 2nd argument, the chunks are cut from long dungeons (ugen/generator_long.py) -> data/chunklong_*.npz.
python -u e9_chunks.py [steps] [long]"""
import sys, os, time
import numpy as np, torch
from multiprocessing import Pool
from common import Run, ROOT
from ugen.qtt import TTBasis
from ugen.tokens import Quantizer
from ugen.tokens_v2 import SeqV2
from ugen.model import LevelTransformer, SIZES
from ugen.train import train, val_loss
from ugen.route import waypoints
from ugen.generator_chunk import sample_chunks
from ugen.generator_long import sample_long_chunks
LONG = len(sys.argv) > 2 and sys.argv[2] == "long"

MODEL = os.path.join(ROOT, "results", "e3l_keep_selftrain_s0", "20261122-213321", "model_seed0_selftrain.pt")
SEEDS = {"train": 700, "test": 800}; CHUNK = 250; dev = "cuda"


def obj_table(o):
    T = np.full((11, 6), -1, np.int16); T[:, 0] = 0
    slots = [(0, o.keys[0] if len(o.keys) > 0 else None), (1, o.doors[0] if len(o.doors) > 0 else None),
             (2, o.keys[1] if len(o.keys) > 1 else None), (3, o.doors[1] if len(o.doors) > 1 else None)]
    slots += [(4 + i, c) for i, c in enumerate(o.chests[:3])]
    for j, c in slots:
        if c is not None: T[j] = (1, c[0], c[1], c[2], -1, -1)
    for i, (z, y, x, s, typ) in enumerate(o.hazards[:4]): T[7 + i] = (1, z, y, x, s, typ)
    return T


def work(a):
    if not LONG: return sample_chunks(a[1], a[0])
    L = sample_long_chunks(a[1], a[0])
    for l in L: l["lid"] = a[0] * 10000 + l["lid"]                      # unique across workers
    return L


def build_split(split, n):
    f = os.path.join(ROOT, "data", f"chunk{'long' if LONG else ''}_{split}.npz")
    if os.path.exists(f): return dict(np.load(f, allow_pickle=True))          # read every array once (npz indexing decompresses)
    jobs = [(SEEDS[split] * 100000 + k, min(CHUNK, n - k * CHUNK)) for k in range((n + CHUNK - 1) // CHUNK)]
    with Pool(12) as p: L = [lv for part in p.map(work, jobs) for lv in part]
    np.savez_compressed(f, G=np.stack([l["grid"] for l in L]), S=np.array([l["start"] for l in L]), T=np.array([l["goal"] for l in L]),
                        OBJ=np.stack([obj_table(l["obj"]) for l in L]), WALK=np.array([l["walk"] for l in L], dtype=object),
                        FACE=np.array([l["face"] for l in L]), EXIT=np.array([l["exit_face"] for l in L]),
                        DEPTH=np.array([l["depth"] for l in L]), FLOORS=np.array([l["floors"] for l in L]),
                        **({k.upper(): np.array([l[k] for l in L]) for k in ("lid", "idx", "rot")} if LONG else {}))
    return dict(np.load(f, allow_pickle=True))


def route_wps(walk, T):
    sp = {tuple(int(v) for v in T[j, 1:4]) for j in range(4) if T[j, 0] == 1}
    wp = set(waypoints(walk)); return [tuple(int(v) for v in c) for c in walk if tuple(c) in wp or tuple(c) in sp]


if __name__ == "__main__":
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
    run = Run("e9_chunks_long" if LONG else "e9_chunks", dict(steps=steps, start=MODEL, long=LONG)); t0 = time.time()
    ctr, cte = build_split("train", 20000), build_split("test", 1000); run.log(f"chunk data ready in {time.time() - t0:.0f}s")
    basis = TTBasis.load(os.path.join(ROOT, "data", "basis_v2_R512_M512.pt"))
    q = np.load(os.path.join(ROOT, "data", "quantizer_v2_M512.npz")); qz = Quantizer.from_state(dict(M=int(q["M"]), NL=int(q["NL"]), lo=q["lo"], hi=q["hi"]))
    fmt = SeqV2(NW=32, M=512)

    def rows_of(d, chunk):
        rows = []; C = basis.encode(d["G"])[:, :512]; Qk = qz.q(C)
        for i in range(len(d["G"])):
            w = route_wps([tuple(c) for c in d["WALK"][i]], d["OBJ"][i])
            if len(w) > 32: continue
            rows.append(fmt.build(w, d["OBJ"][i], Qk[i], face=str(d["FACE"][i]) if chunk else None, depth=int(d["DEPTH"][i]) if chunk else 0))
        t = torch.tensor(np.array(rows), device=dev); return torch.cat([torch.full((len(t), 1), fmt.BOS, device=dev), t], 1)

    Xc, Xct = rows_of(ctr, True), rows_of(cte, True)
    v2 = dict(np.load(os.path.join(ROOT, "data", "v2_train.npz"), allow_pickle=True)); Xs = rows_of(v2, False)
    ns = int(0.95 * len(Xs)); Xs_tr, Xs_va = Xs[:ns], Xs[ns:]                     # same 95/5 split as E3
    run.log(f"sequences: chunks {len(Xc)} train / {len(Xct)} test, standalone {len(Xs_tr)} train / {len(Xs_va)} val")
    model = LevelTransformer(fmt.V, fmt.L, **SIZES["M"]).to(dev); model.load_state_dict(torch.load(MODEL)); model.eval()
    run.log(f"before: val loss chunks {val_loss(model, Xct):.3f}, standalone {val_loss(model, Xs_va):.3f}")
    n = min(len(Xc), len(Xs_tr)); g = torch.Generator(device=dev); g.manual_seed(0)
    mix = torch.cat([Xc[:n], Xs_tr[torch.randperm(len(Xs_tr), device=dev, generator=g)[:n]]])
    train(model, mix, steps, lr=3e-4, batch=48, cosine=True, clip=1.0, bf16=True, seed=11, log=run.log, log_every=1000)
    model.eval(); torch.save(model.state_dict(), run.path("model_chunk.pt"))
    run.metrics.update(val_chunks=val_loss(model, Xct), val_standalone=val_loss(model, Xs_va), minutes=(time.time() - t0) / 60); run.save()
    run.log(f"after: val loss chunks {run.metrics['val_chunks']:.3f}, standalone {run.metrics['val_standalone']:.3f}")
    run.log("done", run.dir)
