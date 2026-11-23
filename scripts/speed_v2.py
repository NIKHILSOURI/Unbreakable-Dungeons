"""Single-level speed of the full v2 pipeline on the GPU (batch 1), plus batched throughput.
Stages: tokens (whole-sequence CUDA graph, route shared across the N detail versions) -> decode N candidates -> pick the best
by tube violations -> object guarantee (lock, stairs, objects, sealing, repair) + independent checker replay.
python -u speed_v2.py <model.pt> [n_levels]"""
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

dev = "cuda"; D = 32; NW, M = 32, 512
tr = np.load(os.path.join(ROOT, "data", "v2_train.npz"), allow_pickle=True)
basis = TTBasis.load(os.path.join(ROOT, "data", "basis_v2_R512_M512.pt")); fmt = SeqV2(NW=NW, M=M)


def route_wps(walk, T):
    sp = {tuple(int(v) for v in T[j, 1:4]) for j in range(4) if T[j, 0] == 1}
    wp = set(waypoints(walk)); return [tuple(int(v) for v in c) for c in walk if tuple(c) in wp or tuple(c) in sp]


keep = [i for i in range(len(tr["G"])) if len(route_wps([tuple(c) for c in tr["WALK"][i]], tr["OBJ"][i])) <= NW]
qz = Quantizer(basis.encode(tr["G"])[keep][:, :M], M)          # same quantiser as training (setup, not timed)
model = LevelTransformer(fmt.V, fmt.L, **SIZES["M"]).to(dev); model.load_state_dict(torch.load(sys.argv[1])); model.eval()
n_lv = int(sys.argv[2]) if len(sys.argv) > 2 else 200
sync = torch.cuda.synchronize; res = {}
connect = make_cleanup(specks=True, debris=True, prune=True, connect=True)

for N in (1, 16):
    gs = FullGraphSampler(model, fmt, N); gen = torch.Generator(device=dev); gen.manual_seed(7)
    for _ in range(3): gs.sample(T=1.0, generator=gen, share_route=True)          # warm-up
    for clean_name, cfn in (("plain", None), ("connect", connect)):
        t_tok, t_pick, t_guar, t_all, ok = [], [], [], [], 0
        for k in range(n_lv):
            sync(); t0 = time.perf_counter()
            seq = gs.sample(T=1.0, generator=gen, share_route=True); sync(); t1 = time.perf_counter()
            p = fmt.parse(seq[0].tolist()); wps, T = p["wps"], p["obj"]
            if len(wps) < 2: continue
            path, _ = rebuild(wps, D); req = tube(path)
            zz, yy, xx, kk = [torch.tensor(a, device=dev) for a in zip(*[(z, y, x, c) for (z, y, x), c in req.items()])]
            grids = basis.decode_t(qz.dq_t(seq[:, fmt.det_start:fmt.det_start + M] - fmt.OFF), M)
            viol = (grids[:, zz, yy, xx] != kk.to(torch.int8)).sum(1); raw = grids[int(viol.argmin())].cpu().numpy()
            t2 = time.perf_counter()
            g, o, rec, walk = guarantee_v2(raw, wps, T, D, cleanup_fn=cfn); t3 = time.perf_counter()
            ok += int(rec["checker_ok"])
            t_tok.append(t1 - t0); t_pick.append(t2 - t1); t_guar.append(t3 - t2); t_all.append(t3 - t0)
        ms = lambda a, q: round(1000 * float(np.percentile(a, q)), 1)
        r = {s: {"median_ms": ms(a, 50), "p95_ms": ms(a, 95)} for s, a in
             (("tokens", t_tok), ("decode_pick", t_pick), ("guarantee_check", t_guar), ("total", t_all))}
        r["levels"] = len(t_all); r["checker_ok"] = ok / max(1, len(t_all))
        res[f"N{N}_{clean_name}"] = r; print(f"N={N} {clean_name}:", json.dumps(r), flush=True)

# batched throughput of the token stage (KV-cache sampler, batch 500)
gen = torch.Generator(device=dev); gen.manual_seed(8); model.sample_fmt(fmt, 50, generator=gen); sync(); t0 = time.perf_counter()
seq = model.sample_fmt(fmt, 500, generator=gen); sync(); t1 = time.perf_counter()
grids = basis.decode_t(qz.dq_t(seq[:, fmt.det_start:fmt.det_start + M] - fmt.OFF), M); sync(); t2 = time.perf_counter()
res["batch500"] = {"tokens_ms_per_level": round(1000 * (t1 - t0) / 500, 2), "decode_ms_per_level": round(1000 * (t2 - t1) / 500, 3)}
print("batch 500:", json.dumps(res["batch500"]), "| GPU", torch.cuda.get_device_name(0), flush=True)
out = os.path.join(ROOT, "results", "speed_v2.json"); json.dump(res, open(out, "w"), indent=1); print("wrote", out)
