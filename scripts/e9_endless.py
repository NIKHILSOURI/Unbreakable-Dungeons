"""E9: endless dungeons as chains of 32^3 chunks (spec 8), with the final model (no chunk training).
Ours: the route's first waypoint is forced to the entrance cell (mirror of the previous exit across the seam) by prefix
tokens; the route is extended to an exit cell on an allowed face (never back, never onto an occupied world cell).
B5 (no entrance): the route is sampled freely and the entrance is prepended afterwards.
Both: decode 16 detail versions (128 tokens), copy the previous chunk's boundary slice into the entrance slice (stitch),
full guarantee with connect on every version, keep the lowest guarantee share. Chain check: every chunk replays in the
independent checker from its entrance to its exit, and every exit is one horizontal move from the next entrance with both
cells walkable. Reported: chains passing, ms per chunk (batch 1, best of 16, all stages), guarantee share, stitch
change, seam-window tile-pattern KL against interior windows, variety within chains.
With a chunk-trained model (4th argument "chunk"): "ours" also gives FACE (the entrance face) and DEPTH (bin min(k // 2, 3))
in the prefix, and the model's own last waypoint is kept as the exit when it lies on an allowed exit face.
python -u e9_endless.py <model.pt> [n_chains] [n_chunks] [chunk]"""
import sys, os, time, json
import numpy as np, torch
from common import Run, ROOT
from ugen.qtt import TTBasis
from ugen.tokens import Quantizer
from ugen.tokens_v2 import SeqV2, FACE, DEPTH0
from ugen.model import LevelTransformer, SIZES
from ugen.fullgraph import FullGraphSampler
from ugen.route import waypoints
from ugen.validator import walkable
from ugen.novelty import variety
from ugen import share_pool

D = 32; dev = "cuda"; KEEP = 128; N = 16
CK = dict(specks=True, debris=True, prune=True, connect=True)
STEP = {"+x": (1, 0), "-y": (0, -1), "+y": (0, 1)}
OPP = {"+x": "-x", "-y": "+y", "+y": "-y"}


def route_wps(walk, T):
    sp = {tuple(int(v) for v in T[j, 1:4]) for j in range(4) if T[j, 0] == 1}
    wp = set(waypoints(walk)); return [tuple(int(v) for v in c) for c in walk if tuple(c) in wp or tuple(c) in sp]


def exit_cell(last, face):
    z, y, x = last; z = min(max(z, 1), D - 2)
    return {"+x": (z, y, D - 1), "-y": (z, 0, x), "+y": (z, D - 1, x)}[face]


def entrance_of(prev_exit, face):
    z, y, x = prev_exit
    return {"+x": (z, y, 0), "-y": (z, D - 1, x), "+y": (z, 0, x)}[face]


def stitch(g, prev, face):
    """Copy the previous chunk's boundary slice into this chunk's entrance slice (face = previous exit face)."""
    g = g.copy()
    if face == "+x": g[:, :, 0] = prev[:, :, D - 1]
    elif face == "-y": g[:, D - 1, :] = prev[:, 0, :]
    else: g[:, 0, :] = prev[:, D - 1, :]
    return g


def window_pair(prev, cur, face, w=8):
    if face == "+x": return np.concatenate([prev[:, :, D - w:], cur[:, :, :w]], 2)
    if face == "-y": return np.concatenate([cur[:, D - w:, :], prev[:, :w, :]], 1).transpose(0, 2, 1)
    return np.concatenate([prev[:, D - w:, :], cur[:, :w, :]], 1).transpose(0, 2, 1)


def hist(Ws):
    h = np.zeros(3 ** 8)
    for X in Ws:
        X = X.astype(np.int64); a, b, c = X.shape; code = np.zeros((a - 1, b - 1, c - 1), np.int64); p = 1
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    code += X[dz:a - 1 + dz, dy:b - 1 + dy, dx:c - 1 + dx] * p; p *= 3
        h += np.bincount(code.ravel(), minlength=3 ** 8)
    h[sum(3 ** i for i in range(8))] = 0; return h


def skl(p, q, eps=1e-6):
    p = p / p.sum() + eps; q = q / q.sum() + eps; p, q = p / p.sum(), q / q.sum()
    return float(0.5 * ((p * np.log(p / q)).sum() + (q * np.log(q / p)).sum()))


if __name__ == "__main__":
    CHUNK = len(sys.argv) > 4 and sys.argv[4] == "chunk"; mp = sys.argv[1]; n_chains = int(sys.argv[2]) if len(sys.argv) > 2 else 20; n_chunks = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    run = Run("e9_endless", dict(chunk_model=CHUNK, model=mp, n_chains=n_chains, n_chunks=n_chunks, N=N, keep=KEEP))
    tr = np.load(os.path.join(ROOT, "data", "v2_train.npz"), allow_pickle=True); Gtr, Otr, Wtr = tr["G"], tr["OBJ"], tr["WALK"]
    kidx = [i for i in range(len(Gtr)) if len(route_wps([tuple(c) for c in Wtr[i]], Otr[i])) <= 32]
    basis = TTBasis.load(os.path.join(ROOT, "data", "basis_v2_R512_M512.pt")); qz = Quantizer(basis.encode(Gtr)[kidx][:, :512], 512)
    fmt = SeqV2(NW=32, M=512); model = LevelTransformer(fmt.V, fmt.L, **SIZES["M"]).to(dev); model.load_state_dict(torch.load(mp)); model.eval()
    fs = FullGraphSampler(model, fmt, N); pool = share_pool.make_pool(12); pool.map(share_pool.share, [])
    stop = fmt.det_start + KEEP; summary = {}
    for P in ([FACE[None], DEPTH0], [FACE[None], DEPTH0, 1, 0, 0]):          # capture both graphs before timing
        fs.sample(T=1.0, prefix=torch.tensor([P] * N, device=dev), share_route=True, stop=stop)
    for mode in ("ours", "B5_no_entrance"):
        chains = []
        for c in range(n_chains):
            rng = np.random.default_rng(100 * c + 7); gen = torch.Generator(device=dev); gen.manual_seed(5000 + c)
            pos, occ, prev, prev_exit, face = (0, 0), {(0, 0)}, None, None, None
            chunks, ok_chain, ms, shares, stitched, seam_w, inner_w, own_ex = [], True, [], [], [], [], [], []
            for k in range(n_chunks):
                torch.cuda.synchronize(); t0 = time.perf_counter()
                ent = None if prev is None else entrance_of(prev_exit, face)
                pre = [FACE[None], DEPTH0] + (list(ent) if (ent is not None and mode == "ours") else [])
                if CHUNK and mode == "ours": pre = [FACE[face or "+x"], DEPTH0 + min(k // 2, 3)] + (list(ent) if ent is not None else [])
                P = torch.tensor([pre] * N, device=dev)
                seq = fs.sample(T=1.0, prefix=P, generator=gen, share_route=True, stop=stop)
                p = fmt.parse(seq[0].tolist()); wps, T = list(p["wps"]), p["obj"]
                if ent is not None and (mode != "ours" or not wps or tuple(wps[0]) != ent): wps = [ent] + [w for w in wps if tuple(w) != ent]
                if len(wps) < 1: wps = [(int(rng.integers(1, 30)), int(rng.integers(0, 32)), int(rng.integers(0, 32)))]
                allowed = [f for f in ("+x", "-y", "+y") if (pos[0] + STEP[f][0], pos[1] + STEP[f][1]) not in occ]   # never back, never onto a used cell
                ef = allowed[int(rng.integers(len(allowed)))]
                if CHUNK and mode == "ours":                  # keep the model's own exit when it is on an allowed face
                    lz, ly, lx = wps[-1]; own = {"+x": lx == D - 1, "-y": ly == 0, "+y": ly == D - 1}
                    hit = [f for f in allowed if own[f]]
                    if hit: ef = hit[0]
                own_ex.append(tuple(wps[-1]) == exit_cell(tuple(wps[-1]), ef)); ex = exit_cell(tuple(wps[-1]), ef); wps = [tuple(w) for w in wps] + ([ex] if tuple(wps[-1]) != ex else [])
                cq = qz.dq_t(seq[:, fmt.det_start:fmt.det_start + 512] - fmt.OFF).clone(); cq[:, KEEP:] = 0.0
                raws0 = basis.decode_t(cq, 512).cpu().numpy()
                raws = np.stack([stitch(r, prev, face) for r in raws0]) if prev is not None else raws0
                outs = pool.map(share_pool.full, [(r, wps, T, D, CK) for r in raws])
                b = int(np.argmin([o[2]["guarantee_share"] for o in outs])); g, o, rec, walk = outs[b]
                torch.cuda.synchronize(); ms.append(1000 * (time.perf_counter() - t0))
                s_ok = rec["checker_ok"] and rec["playable_final"] and tuple(rec["start"]) == tuple(wps[0]) and tuple(rec["goal"]) == ex
                if prev is not None:                       # seam: entrance is the mirror of the previous exit, both walkable
                    s_ok = s_ok and tuple(rec["start"]) == entrance_of(prev_exit, face) and walkable(prev, *prev_exit) and walkable(g, *rec["start"])
                    seam_w.append(window_pair(prev, g, face)); stitched.append(float((raws0[b] != raws[b]).sum()) / (D * D))
                inner_w.append(g[:, :, 8:24])
                ok_chain = ok_chain and bool(s_ok); shares.append(rec["guarantee_share"]); chunks.append(g)
                pos = (pos[0] + STEP[ef][0], pos[1] + STEP[ef][1]); occ.add(pos); prev, prev_exit, face = g, ex, ef
            chains.append(dict(own_exit=float(np.mean(own_ex)) if own_ex else 0.0, ok=ok_chain, ms_median=float(np.median(ms)), ms_p95=float(np.percentile(ms, 95)), share=float(np.mean(shares)),
                               stitch_changed=float(np.mean(stitched)) if stitched else 0.0,
                               seam_tpkl=skl(hist(seam_w), hist(inner_w)), variety=variety(np.stack(chunks))))
            run.log(mode, f"chain {c}", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in chains[-1].items()}))
            if c == 0: np.savez_compressed(run.path(f"chain0_{mode}.npz"), G=np.stack(chunks[:12]))
        summary[mode] = dict(chains=len(chains), chains_ok=sum(x["ok"] for x in chains),
                             **{k: float(np.mean([x[k] for x in chains])) for k in ("ms_median", "ms_p95", "share", "stitch_changed", "seam_tpkl", "variety", "own_exit")})
        run.metrics["summary"] = summary; run.metrics[f"chains_{mode}"] = chains; run.save(); run.log(mode, json.dumps(summary[mode]))
    pool.close(); pool.join(); run.log("done", run.dir)
