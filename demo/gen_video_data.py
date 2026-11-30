"""Data for the generation video (demo/gen_video.html): one real run of the final model (E3l seed 0, synthetic
dungeons), every stage as the pipeline produced it, not re-encoded afterwards:
  route and object table as the model wrote them; the model's own detail tokens decoded after each token (k = 1..128,
  open-space score = air logit minus the best other class, the top cells kept as blobs); the 16 candidates' raw floors
  and guarantee shares; the cells the guarantee changed; the final level in the viewer's tile style.
python -u demo/gen_video_data.py [seed]  ->  demo/gen_video_data.json (regenerable, not in git)"""
import sys, os, json, time
import numpy as np, torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from ugen.qtt import TTBasis, bits, order
from ugen.tokens import Quantizer
from ugen.tokens_v2 import SeqV2
from ugen.model import LevelTransformer, SIZES
from ugen.fullgraph import FullGraphSampler
from ugen.guarantee_v2 import guarantee_v2
from ugen.cleanup import make_cleanup
from ugen.voxels import AIR, SOLID, STAIR
from ugen.validator import walkable
from export_viewer import scene

D, KEEP, N = 32, 128, 16
MODEL = os.path.join(ROOT, "results", "e3l_keep_selftrain_s0", "20261122-213321", "model_seed0_selftrain.pt")
KS = list(range(1, 33)) + list(range(36, 129, 4))


def floors(g):
    """Walkable floor cells in the viewer's [x, height, y, on_stair] order."""
    return [[int(x), int(z), int(y), int(g[z - 1, y, x] == STAIR)] for z, y, x in zip(*np.nonzero(g == AIR)) if walkable(g, z, y, x)]


def pts(mask):
    return [[int(x), int(z), int(y)] for z, y, x in zip(*np.nonzero(mask))]


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    basis = TTBasis.load(os.path.join(ROOT, "data", "basis_v2_R512_M512.pt")); L = basis.L()
    q = np.load(os.path.join(ROOT, "data", "quantizer_v2_M512.npz")); qz = Quantizer.from_state(dict(M=int(q["M"]), NL=int(q["NL"]), lo=q["lo"], hi=q["hi"]))
    fmt = SeqV2(NW=32, M=512); model = LevelTransformer(fmt.V, fmt.L, **SIZES["M"]).cuda()
    model.load_state_dict(torch.load(MODEL, map_location="cuda")); model.eval()
    cf = make_cleanup(specks=True, debris=True, prune=True, connect=True); stop = fmt.det_start + KEEP
    fs = FullGraphSampler(model, fmt, N); gen = torch.Generator(device="cuda")
    gen.manual_seed(999); fs.sample(T=1.0, generator=gen, share_route=True, stop=stop); torch.cuda.synchronize()   # graph capture
    while True:                                          # same rule as show_one.py: a level with a key-door pair
        gen.manual_seed(seed); t0 = time.perf_counter()
        seq = fs.sample(T=1.0, generator=gen, share_route=True, stop=stop); torch.cuda.synchronize(); t1 = time.perf_counter()
        p = fmt.parse(seq[0].tolist()); wps, T = p["wps"], p["obj"]
        C = qz.dq_t(seq[:, fmt.det_start:fmt.det_start + 512] - fmt.OFF).clone(); C[:, KEEP:] = 0.0
        raws = basis.decode_t(C, 512).cpu().numpy()
        if len(wps) >= 2 and T[0, 0] == 1 and T[1, 0] == 1: break
        seed += 1
    t2 = time.perf_counter(); res = [guarantee_v2(raws[b], wps, T, D, cleanup_fn=cf) for b in range(N)]; t3 = time.perf_counter()
    shares = [float(r[2]["guarantee_share"]) for r in res]; b = int(np.argmin(shares))
    raw = raws[b]; g, o, rec, walk = res[b]; s, t = rec["start"], rec["goal"]
    assert rec["checker_ok"], "the chosen level must pass the checker"

    # blobs: the chosen candidate's own codes, decoded with only the first k tokens
    B = bits(D); _, inv = order(D); n_keep = int(min(6000, (raw == AIR).sum())); blobs = {}
    for k in KS:
        lg = (C[b:b + 1, :k] @ L[:, :k].T).reshape(1, *[2] * (3 * B), 3).permute(0, *[int(i) + 1 for i in inv]).reshape(D, D, D, 3)
        score = (lg[..., AIR] - torch.maximum(lg[..., SOLID], lg[..., STAIR])).cpu().numpy(); score[0] = score[-1] = -1e9
        flat = np.argsort(-score.ravel())[:n_keep]; zz, yy, xx = np.unravel_index(flat, score.shape)
        v = score.ravel()[flat]; a = (v - v.min()) / max(1e-9, v.max() - v.min())
        blobs[str(k)] = np.stack([xx, zz, yy, np.round(a * 100)], 1).astype(int).tolist()

    T_ = T.tolist()
    obj = dict(keys=[T_[i][1:4] for i in (0, 2) if T_[i][0] == 1], doors=[T_[i][1:4] for i in (1, 3) if T_[i][0] == 1],
               chests=[T_[i][1:4] for i in (4, 5, 6) if T_[i][0] == 1], hazards=[T_[i][1:6] for i in range(7, 11) if T_[i][0] == 1])
    xzy = lambda c: [int(c[2]), int(c[0]), int(c[1])]                     # (z, y, x) -> viewer (x, height, y)
    out = dict(seed=seed, chosen=b, shares=shares, route=[xzy(w) for w in wps],
               objects=dict(keys=[xzy(c) for c in obj["keys"]], doors=[xzy(c) for c in obj["doors"]],
                            chests=[xzy(c) for c in obj["chests"]], hazards=[xzy(h[:3]) + [int(h[3]), int(h[4])] for h in obj["hazards"]]),
               ks=KS, blobs=blobs, candidates=[floors(r) for r in raws],
               carved=pts((raw != AIR) & (g == AIR)), filled=pts((raw == AIR) & (g != AIR)),
               final=scene(g, s, t, o, walk, seed, None, "final"),
               numbers=dict(tokens_16_ms=round(1000 * (t1 - t0)), guarantee_16_ms_one_core=round(1000 * (t3 - t2)),
                            share=rec["guarantee_share"], changed=int((g != raw).sum()), open_cells=int(rec["open_cells"]),
                            n_route=len(wps), checker_ok=bool(rec["checker_ok"]), walk_len=len(walk)))
    f = os.path.join(ROOT, "demo", "gen_video_data.json"); json.dump(out, open(f, "w"), separators=(",", ":"))
    print(f"seed {seed}, candidate {b}, share {shares[b]:.4f} (worst {max(shares):.4f}), route {len(wps)}, changed {out['numbers']['changed']}",
          f"carved {len(out['carved'])} filled {len(out['filled'])}, {os.path.getsize(f) // 1024} KB")
