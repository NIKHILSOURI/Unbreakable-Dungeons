"""E11 CPU row (spec 11.5): single-level latency on the CPU with 2 threads, no GPU. Same pipeline as the GPU row:
tokens (eager whole-sequence sampler, stops after 128 detail tokens), decode, connect + full guarantee + checker. N = 1 and
best of 16 picked by tube violations (one guarantee). python -u e11_cpu.py <model.pt> [n_levels]"""
import sys, os, time, json
import numpy as np, torch
torch.set_num_threads(2)
from common import ROOT
from ugen.qtt import TTBasis
from ugen.tokens import Quantizer
from ugen.tokens_v2 import SeqV2
from ugen.model import LevelTransformer, SIZES
from ugen.fullgraph import FullGraphSampler
from ugen.route import waypoints, rebuild, tube
from ugen.guarantee_v2 import guarantee_v2
from ugen.cleanup import make_cleanup

if __name__ == "__main__":
    n_lv = int(sys.argv[2]) if len(sys.argv) > 2 else 20; KEEP = 128
    tr = np.load(os.path.join(ROOT, "data", "v2_train.npz"), allow_pickle=True); G, W, O = tr["G"], tr["WALK"], tr["OBJ"]
    def route_wps(walk, T):
        sp = {tuple(int(v) for v in T[j, 1:4]) for j in range(4) if T[j, 0] == 1}
        wp = set(waypoints(walk)); return [tuple(int(v) for v in c) for c in walk if tuple(c) in wp or tuple(c) in sp]
    kidx = [i for i in range(len(G)) if len(route_wps([tuple(c) for c in W[i]], O[i])) <= 32]
    basis = TTBasis.load(os.path.join(ROOT, "data", "basis_v2_R512_M512.pt"), device="cpu"); q = np.load(os.path.join(ROOT, "data", "quantizer_v2_M512.npz")); qz = Quantizer.from_state(dict(M=int(q["M"]), NL=int(q["NL"]), lo=q["lo"], hi=q["hi"]))   # the training quantiser
    fmt = SeqV2(NW=32, M=512); model = LevelTransformer(fmt.V, fmt.L, **SIZES["M"]); model.load_state_dict(torch.load(sys.argv[1], map_location="cpu")); model.eval()
    cf = make_cleanup(specks=True, debris=True, prune=True, connect=True); stop = fmt.det_start + KEEP; res = {}
    for N in (1, 16):
        fs = FullGraphSampler(model, fmt, N); gen = torch.Generator(); gen.manual_seed(7); t_tok, t_all = [], []
        for k in range(n_lv):
            t0 = time.perf_counter()
            seq = fs.sample_eager(T=1.0, generator=gen, share_route=True, stop=stop); t1 = time.perf_counter()
            p = fmt.parse(seq[0].tolist()); wps, T = p["wps"], p["obj"]
            if len(wps) < 2: continue
            c = qz.dq_t(seq[:, fmt.det_start:fmt.det_start + 512] - fmt.OFF).clone(); c[:, KEEP:] = 0.0
            grids = basis.decode_t(c, 512)
            req = tube(rebuild(wps, 32)[0]); zz, yy, xx, kk = [torch.tensor(a) for a in zip(*[(z, y, x, v) for (z, y, x), v in req.items()])]
            b = int((grids[:, zz, yy, xx] != kk.to(torch.int8)).sum(1).argmin())
            g, o, rec, walk = guarantee_v2(grids[b].numpy(), wps, T, 32, cleanup_fn=cf); t2 = time.perf_counter()
            t_tok.append(t1 - t0); t_all.append(t2 - t0)
        res[f"N{N}"] = dict(tokens_median_ms=1000 * float(np.median(t_tok)), total_median_ms=1000 * float(np.median(t_all)),
                            total_p95_ms=1000 * float(np.percentile(t_all, 95)), levels=len(t_all))
        print(f"CPU 2 threads N={N}:", json.dumps({k: round(v, 1) for k, v in res[f'N{N}'].items()}), flush=True)
    import platform; res["cpu"] = platform.processor(); res["torch"] = torch.__version__
    json.dump(res, open(os.path.join(ROOT, "results", "speed_cpu.json"), "w"), indent=1)
