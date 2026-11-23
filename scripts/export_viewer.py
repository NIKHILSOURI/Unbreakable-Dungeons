"""Export dungeons for the 3D viewer (demo/viewer): three stages per level.
  splats  : the tensor-train decode from the first k tokens (k = 8, 32), as soft air-probability blobs
  boxes   : the final voxel layout (floor blocks)
  dungeon : the asset view: floor tiles, walls facing rooms, parapets at drops, steps, torches, props, objects
python -u export_viewer.py <out.json> [source: real|<npz of generated levels>]"""
import sys, os, json
import numpy as np, torch
from common import ROOT
from ugen.voxels import AIR, SOLID, STAIR, HORIZ
from ugen.validator import walkable
from ugen.qtt import TTBasis, from_logits_t, bits, order
from ugen.objects import Objects

D = 32


def obj_from_table(T):
    o = Objects()
    for slot in range(4):
        if T[slot, 0] == 1: (o.keys if slot % 2 == 0 else o.doors).append(tuple(int(v) for v in T[slot, 1:4]))
    for c in range(3):
        if T[4 + c, 0] == 1: o.chests.append(tuple(int(v) for v in T[4 + c, 1:4]))
    for h in range(4):
        if T[7 + h, 0] == 1: o.hazards.append(tuple(int(v) for v in T[7 + h, 1:6]))
    return o


def splats(basis, g, ks=(8, 32, 128), max_pts=5000):
    L = basis.L(); X = torch.as_tensor(g[None], device=L.device)
    from ugen.qtt import to_qtt_t
    c = to_qtt_t(X) @ L; out = {}
    B = bits(D); _, inv = order(D)
    for k in ks:
        lg = (c[:, :k] @ L[:, :k].T).reshape(1, *[2] * (3 * B), 3).permute(0, *[int(i) + 1 for i in inv]).reshape(D, D, D, 3)
        score = (lg[..., AIR] - torch.maximum(lg[..., SOLID], lg[..., STAIR])).cpu().numpy()   # how much more open than solid
        score[0] = -1e9; score[-1] = -1e9
        n_keep = min(max_pts, int(0.035 * D ** 3))                          # about the real open fraction
        flat = np.argsort(-score.ravel())[:n_keep]; zz, yy, xx = np.unravel_index(flat, score.shape)
        v = score.ravel()[flat]; vals = (v - v.min()) / max(1e-9, v.max() - v.min())   # 0..1 within the kept set
        out[str(k)] = np.stack([xx, zz, yy, np.round(vals * 100)], 1).astype(int).tolist()
    return out


def scene(g, s, t, obj, walk, seed, basis=None, title=""):
    rng = np.random.default_rng(seed)
    W = np.zeros(g.shape, bool)
    for z, y, x in zip(*np.nonzero(g == AIR)):
        if walkable(g, z, y, x): W[z, y, x] = True
    floors = [[int(x), int(z), int(y), int(g[z - 1, y, x] == STAIR)] for z, y, x in zip(*np.nonzero(W))]
    walls, corners = [], {}
    for z, y, x in zip(*np.nonzero(W)):
        for d, (dy, dx) in enumerate(HORIZ):
            ny, nx = y + dy, x + dx
            if 0 <= ny < D and 0 <= nx < D and any(0 < z + dz < D - 1 and W[z + dz, ny, nx] for dz in (0, 1, -1)):
                continue
            if not (0 <= ny < D and 0 <= nx < D) or g[z, ny, nx] != AIR: kind = 1        # wall
            else: kind = 0                                                         # parapet at a drop
            walls.append([int(x), int(z), int(y), d, kind]); corners.setdefault((z, y, x), []).append(d)
    # torches: on full walls, spread out
    wall_full = [w for w in walls if w[4] == 1]
    torches, used = [], set()
    for w in sorted(wall_full, key=lambda w: (w[1], w[2], w[0])):
        key = (w[1], w[2] // 4, w[0] // 4, w[3])
        if key in used or rng.random() > 0.55: continue
        used.add(key); torches.append(w[:4])
    walkset = {tuple(c) for c in (walk or [])}
    taken = walkset | set(obj.keys) | set(obj.doors) | set(obj.chests) | obj.hazard_cells() | {tuple(s), tuple(t)}
    props = []
    for (z, y, x), ds in corners.items():
        if (z, y, x) in taken or g[z - 1, y, x] == STAIR: continue
        if ({0, 1} & set(ds)) and ({2, 3} & set(ds)) and rng.random() < 0.3:
            props.append([int(x), int(z), int(y), int(rng.integers(3))])               # 0 crate, 1 barrel, 2 crate stack
    o = dict(keys=[[c[2], c[0], c[1]] for c in obj.keys], doors=[[c[2], c[0], c[1]] for c in obj.doors],
             chests=[[c[2], c[0], c[1]] for c in obj.chests], hazards=[[h[2], h[0], h[1], h[3], h[4]] for h in obj.hazards])
    out = dict(title=title, floors=floors, walls=walls, torches=torches, props=props, objects=o,
               start=[int(s[2]), int(s[0]), int(s[1])], goal=[int(t[2]), int(t[0]), int(t[1])],
               walk=[[int(c[2]), int(c[0]), int(c[1])] for c in (walk or [])],
               stats=dict(floors=int(len({f[1] for f in floors if f[3] == 0 and sum(1 for q in floors if q[1] == f[1]) > 30})),
                          keys=len(obj.keys), chests=len(obj.chests), hazards=len(obj.hazards), walk=len(walk or [])))
    if basis is not None: out["splats"] = splats(basis, g)
    return out


if __name__ == "__main__":
    outp = sys.argv[1]; src = sys.argv[2] if len(sys.argv) > 2 else "real"; n = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    fit = os.path.join(ROOT, "data", "v2_train.npz"); fit = fit if os.path.exists(fit) else os.path.join(ROOT, "data", "v2_val.npz")
    bfile = os.path.join(ROOT, "data", "viewer_basis_fit_on_" + os.path.basename(fit).split("_")[1].split(".")[0] + ".pt")
    if os.path.exists(bfile): basis = TTBasis.load(bfile)
    else:
        Gf = np.load(fit, allow_pickle=True)["G"][:4000]
        basis = TTBasis.fit(lambda: [Gf[i:i + 500] for i in range(0, len(Gf), 500)], D, [8, 64, 256, 256, 256, 256]); basis.save(bfile)
    scenes = []
    if src == "real":
        d = np.load(os.path.join(ROOT, "data", "v2_test.npz"), allow_pickle=True)
        idx = [i for i in range(len(d["G"])) if d["OBJ"][i][:, 0].sum() >= 3][:n]
        for i in idx:
            scenes.append(scene(d["G"][i], tuple(d["S"][i]), tuple(d["T"][i]), obj_from_table(d["OBJ"][i]), d["WALK"][i], i, basis,
                                f"Training dungeon #{i}"))
    else:
        d = np.load(src, allow_pickle=True)
        for i in range(min(n, len(d["G"]))):
            scenes.append(scene(d["G"][i], tuple(d["S"][i]), tuple(d["T"][i]), obj_from_table(d["OBJ"][i]), list(d["WALK"][i]), i, basis,
                                str(d["TITLE"][i]) if "TITLE" in d else f"Generated dungeon #{i}"))
    json.dump(scenes, open(outp, "w"), separators=(",", ":"))
    print("wrote", outp, len(scenes), "scenes", os.path.getsize(outp) // 1024, "KB")
