"""E9 depth control (spec v5): does the DEPTH token steer difficulty? For each depth bin b in 0..3, n chunks from the
chunk-trained model with prefix [FACE, DEPTH_b, entrance cell] (random entrance face, floor height and position, the same
entrances for every bin), best of 16 by real guarantee share, full guarantee with connect. Measured per chunk:
witness length (the shortest key-respecting walk, what an A* bot plays), height changes along the witness, hazard zones,
key-door pairs (final level, and as written by the model), guarantee share. Reported: Spearman rho between b and each
measure with its p-value, the shuffled-depth null (mean |rho| when b is permuted, 1,000 permutations), and the same rho
on the generator's own chunk test set (what the difficulty schedule puts in the data).
python -u e9_depth.py <model_chunk.pt> [n_per_bin] [chunk|chunklong: data set for the reference rho]"""
import sys, os, json, time
import numpy as np, torch
from scipy.stats import spearmanr
from common import Run, ROOT
from ugen.qtt import TTBasis
from ugen.tokens import Quantizer
from ugen.tokens_v2 import SeqV2, FACE, DEPTH0
from ugen.model import LevelTransformer, SIZES
from ugen.fullgraph import FullGraphSampler
from ugen.generator_chunk import ENTRY, EXITS, HEIGHTS, entry_cell
from ugen import share_pool

D = 32; dev = "cuda"; KEEP = 128; N = 16
CK = dict(specks=True, debris=True, prune=True, connect=True)
EXIT_AT = {"+x": lambda z, y, x: (z, y, D - 1), "-y": lambda z, y, x: (z, 0, x), "+y": lambda z, y, x: (z, D - 1, x)}
ON = {"+x": lambda z, y, x: x == D - 1, "-y": lambda z, y, x: y == 0, "+y": lambda z, y, x: y == D - 1}


def zchanges(walk): return int(sum(1 for a, b in zip(walk, walk[1:]) if a[0] != b[0]))


def table(depth, M):
    out = {}
    for k, v in M.items():
        v = np.asarray(v, float); r, p = spearmanr(depth, v); rng = np.random.default_rng(0)
        null = np.mean([abs(spearmanr(rng.permutation(depth), v)[0]) for _ in range(1000)])
        out[k] = dict(rho=float(r), p=float(p), null_abs_rho=float(null), by_bin=[float(v[depth == b].mean()) for b in range(4)])
    return out


if __name__ == "__main__":
    mp = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    run = Run("e9_depth", dict(data=sys.argv[3] if len(sys.argv) > 3 else "chunk", model=mp, n_per_bin=n, N=N, keep=KEEP)); t0 = time.time()
    basis = TTBasis.load(os.path.join(ROOT, "data", "basis_v2_R512_M512.pt"))
    q = np.load(os.path.join(ROOT, "data", "quantizer_v2_M512.npz")); qz = Quantizer.from_state(dict(M=int(q["M"]), NL=int(q["NL"]), lo=q["lo"], hi=q["hi"]))
    fmt = SeqV2(NW=32, M=512); model = LevelTransformer(fmt.V, fmt.L, **SIZES["M"]).to(dev); model.load_state_dict(torch.load(mp)); model.eval()
    fs = FullGraphSampler(model, fmt, N); pool = share_pool.make_pool(12); stop = fmt.det_start + KEEP
    erng = np.random.default_rng(42)
    ents = []
    for i in range(n):
        f = ENTRY[int(erng.integers(3))]; ents.append((f, entry_cell(f, HEIGHTS[int(erng.integers(4))], int(erng.integers(3, D - 3)), D), int(erng.integers(1 << 30))))
    rows = []
    for b in range(4):
        for i, (face, ent, sd) in enumerate(ents):
            gen = torch.Generator(device=dev); gen.manual_seed(sd)
            P = torch.tensor([[FACE[face], DEPTH0 + b, *ent]] * N, device=dev)
            seq = fs.sample(T=1.0, prefix=P, generator=gen, share_route=True, stop=stop)
            p = fmt.parse(seq[0].tolist()); wps, T = [tuple(w) for w in p["wps"]], p["obj"]
            if not wps or wps[0] != tuple(ent): wps = [tuple(ent)] + [w for w in wps if w != tuple(ent)]
            own = [f for f in EXITS[face] if ON[f](*wps[-1])]
            ef = own[0] if own else EXITS[face][int(np.random.default_rng(sd).integers(len(EXITS[face])))]
            ex = EXIT_AT[ef](*wps[-1]); ex = (min(max(ex[0], 1), D - 2), ex[1], ex[2])
            if wps[-1] != ex: wps = wps + [ex]
            cq = qz.dq_t(seq[:, fmt.det_start:fmt.det_start + 512] - fmt.OFF).clone(); cq[:, KEEP:] = 0.0
            raws = basis.decode_t(cq, 512).cpu().numpy()
            outs = pool.map(share_pool.full, [(r, wps, T, D, CK) for r in raws])
            k = int(np.argmin([o[2]["guarantee_share"] for o in outs])); g, o, rec, walk = outs[k]
            rows.append(dict(b=b, ok=bool(rec["checker_ok"]), own_exit=bool(own), walk=len(walk or []), zchanges=zchanges(walk or []),
                             hazards=len(o.hazards), pairs=len(o.doors), pairs_tokens=int(T[1, 0] == 1) + int(T[3, 0] == 1),
                             hazards_tokens=int(sum(T[7:, 0] == 1)), share=float(rec["guarantee_share"])))
        run.log(f"bin {b}: {n} chunks, {time.time() - t0:.0f}s")
    dep = np.array([r["b"] for r in rows]); keys = ["walk", "zchanges", "hazards", "hazards_tokens", "pairs", "pairs_tokens", "share"]
    run.metrics["model"] = table(dep, {k: [r[k] for r in rows] for k in keys})
    run.metrics["checker_ok"] = float(np.mean([r["ok"] for r in rows])); run.metrics["own_exit"] = float(np.mean([r["own_exit"] for r in rows]))
    te = dict(np.load(os.path.join(ROOT, "data", f"{sys.argv[3] if len(sys.argv) > 3 else 'chunk'}_test.npz"), allow_pickle=True))
    W = [list(map(tuple, w)) for w in te["WALK"]]
    run.metrics["data"] = table(te["DEPTH"], dict(walk=[len(w) for w in W], zchanges=[zchanges(w) for w in W],
                                                  hazards=[int(sum(t[7:, 0] == 1)) for t in te["OBJ"]], pairs=[int(t[1, 0] == 1) + int(t[3, 0] == 1) for t in te["OBJ"]]))
    run.metrics["rows"] = rows; run.save()
    for src in ("model", "data"):
        for k, v in run.metrics[src].items():
            run.log(f"{src:5s} {k:15s} rho {v['rho']:+.3f} p {v['p']:.1e} null|rho| {v['null_abs_rho']:.3f} by bin {[round(x, 2) for x in v['by_bin']]}")
    run.log("checker ok", run.metrics["checker_ok"], "own exit", run.metrics["own_exit"]); pool.close(); pool.join(); run.log("done", run.dir)
