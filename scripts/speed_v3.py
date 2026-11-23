"""Single-level speed of the final v2 pipeline (batch 1) and batched throughput.
Stages: tokens (whole-sequence CUDA graph, route shared across the N detail versions, sampler stops after `keep` detail
tokens) -> decode N candidates -> guarantee + checker. Pick: 'tube' = fewest tube violations, then one guarantee;
'share' = every candidate guaranteed on the CPU pool, lowest guarantee share kept.
python -u speed_v3.py <model.pt> [n_levels] [keep]"""
import sys, os, time, json
import numpy as np, torch
from common import ROOT
from ugen.qtt import TTBasis
from ugen.tokens import Quantizer
from ugen.tokens_v2 import SeqV2
from ugen.model import LevelTransformer, SIZES
from ugen.fullgraph import FullGraphSampler
from ugen.route import waypoints, rebuild, tube
from ugen.guarantee_v2 import guarantee_v2
from ugen.cleanup import make_cleanup
from ugen import share_pool

dev = "cuda"; D = 32; NW, M = 32, 512
CK = dict(specks=True, debris=True, prune=True, connect=True)


def route_wps(walk, T):
    sp = {tuple(int(v) for v in T[j, 1:4]) for j in range(4) if T[j, 0] == 1}
    wp = set(waypoints(walk)); return [tuple(int(v) for v in c) for c in walk if tuple(c) in wp or tuple(c) in sp]


if __name__ == "__main__":
    tr = np.load(os.path.join(ROOT, "data", "v2_train.npz"), allow_pickle=True)
    basis = TTBasis.load(os.path.join(ROOT, "data", "basis_v2_R512_M512.pt")); fmt = SeqV2(NW=NW, M=M)
    G, WALK, OBJ = tr["G"], tr["WALK"], tr["OBJ"]                # read each array once (npz access decompresses every time)
    kidx = [i for i in range(len(G)) if len(route_wps([tuple(c) for c in WALK[i]], OBJ[i])) <= NW]
    qz = Quantizer(basis.encode(G)[kidx][:, :M], M)          # same quantiser as training (setup, not timed)
    model = LevelTransformer(fmt.V, fmt.L, **SIZES["M"]).to(dev); model.load_state_dict(torch.load(sys.argv[1])); model.eval()
    n_lv = int(sys.argv[2]) if len(sys.argv) > 2 else 60; keep = int(sys.argv[3]) if len(sys.argv) > 3 else M
    stop = fmt.det_start + keep if keep < M else None
    sync = torch.cuda.synchronize; res = dict(keep=keep, sequence_tokens=stop or fmt.L); connect = make_cleanup(**CK)
    pool = share_pool.make_pool(12); pool.map(share_pool.share, [])     # workers up before timing

    def codes(seq):
        c = qz.dq_t(seq[:, fmt.det_start:fmt.det_start + M] - fmt.OFF)
        if keep < M: c[:, keep:] = 0.0
        return c

    for N in (1, 16):
        gs = FullGraphSampler(model, fmt, N); gen = torch.Generator(device=dev); gen.manual_seed(7)
        for _ in range(3): gs.sample(T=1.0, generator=gen, share_route=True, stop=stop)       # warm-up + capture
        for pick in (("tube", "share") if N > 1 else ("tube",)):
            t_tok, t_pick, t_guar, t_all, ok = [], [], [], [], 0
            for k in range(n_lv):
                sync(); t0 = time.perf_counter()
                seq = gs.sample(T=1.0, generator=gen, share_route=True, stop=stop); sync(); t1 = time.perf_counter()
                p = fmt.parse(seq[0].tolist()); wps, T = p["wps"], p["obj"]
                if len(wps) < 2: continue
                grids = basis.decode_t(codes(seq), M)
                if pick == "tube":
                    path, _ = rebuild(wps, D); req = tube(path)
                    zz, yy, xx, kk = [torch.tensor(a, device=dev) for a in zip(*[(z, y, x, c) for (z, y, x), c in req.items()])]
                    viol = (grids[:, zz, yy, xx] != kk.to(torch.int8)).sum(1); raw = grids[int(viol.argmin())].cpu().numpy()
                    t2 = time.perf_counter(); g, o, rec, walk = guarantee_v2(raw, wps, T, D, cleanup_fn=connect)
                else:
                    gn = grids.cpu().numpy(); t2 = time.perf_counter()
                    outs = pool.map(share_pool.full, [(x, wps, T, D, CK) for x in gn])
                    g, o, rec, walk = min(outs, key=lambda q: q[2]["guarantee_share"])
                t3 = time.perf_counter(); ok += int(rec["checker_ok"])
                t_tok.append(t1 - t0); t_pick.append(t2 - t1); t_guar.append(t3 - t2); t_all.append(t3 - t0)
            ms = lambda a, q: round(1000 * float(np.percentile(a, q)), 1)
            r = {s: {"median_ms": ms(a, 50), "p95_ms": ms(a, 95)} for s, a in
                 (("tokens", t_tok), ("decode", t_pick), ("guarantee_check", t_guar), ("total", t_all))}
            r["levels"] = len(t_all); r["checker_ok"] = ok / max(1, len(t_all))
            res[f"N{N}_connect_{pick}"] = r; print(f"keep {keep} N={N} connect pick={pick}:", json.dumps(r), flush=True)
        del gs; torch.cuda.empty_cache()

    B = 500; gs = FullGraphSampler(model, fmt, B); gen = torch.Generator(device=dev); gen.manual_seed(8)
    gs.sample(T=1.0, generator=gen, stop=stop); sync(); t0 = time.perf_counter()
    for _ in range(4): seq = gs.sample(T=1.0, generator=gen, stop=stop)
    sync(); t1 = time.perf_counter()
    res["batch"] = {"batch": B, "tokens_ms_per_level": round(1000 * (t1 - t0) / (4 * B), 2), "levels_per_s": round(4 * B / (t1 - t0), 1)}
    print("batch:", json.dumps(res["batch"]), "| GPU", torch.cuda.get_device_name(0), flush=True)
    out = os.path.join(ROOT, "results", f"speed_v3_k{keep}.json"); json.dump(res, open(out, "w"), indent=1); print("wrote", out)
    pool.close(); pool.join()
