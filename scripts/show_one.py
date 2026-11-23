"""One dungeon, complete: generate a fresh level with the final model (E3l, seed 0), best of 16 picked by real
guarantee share, connect cleanup, 128 detail tokens; keep every stage and render it.
Outputs in results/one_dungeon/: one_dungeon.png (stages + floor plans + numbers), one_dungeon.json (all tokens,
route, objects, guarantee record), one_dungeon.npz (raw and final grids), one_dungeon_viewer.html (3D viewer).
python -u show_one.py [seed]"""
import sys, os, json, time
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from common import ROOT
from ugen.qtt import TTBasis
from ugen.tokens import Quantizer
from ugen.tokens_v2 import SeqV2
from ugen.model import LevelTransformer, SIZES
from ugen.fullgraph import FullGraphSampler
from ugen.guarantee_v2 import guarantee_v2
from ugen.cleanup import make_cleanup
from ugen.voxels import AIR, STAIR
from ugen.validator import walkable
from ugen import render
from export_viewer import scene

D, KEEP, N = 32, 128, 16
MODEL = os.path.join(ROOT, "results", "e3l_keep_selftrain_s0", "20261122-213321", "model_seed0_selftrain.pt")
OUT = os.path.join(ROOT, "results", "one_dungeon"); os.makedirs(OUT, exist_ok=True)

if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    basis = TTBasis.load(os.path.join(ROOT, "data", "basis_v2_R512_M512.pt"))
    q = np.load(os.path.join(ROOT, "data", "quantizer_v2_M512.npz")); qz = Quantizer.from_state(dict(M=int(q["M"]), NL=int(q["NL"]), lo=q["lo"], hi=q["hi"]))
    fmt = SeqV2(NW=32, M=512); model = LevelTransformer(fmt.V, fmt.L, **SIZES["M"]).cuda()
    model.load_state_dict(torch.load(MODEL, map_location="cuda")); model.eval()
    cf = make_cleanup(specks=True, debris=True, prune=True, connect=True); stop = fmt.det_start + KEEP
    fs = FullGraphSampler(model, fmt, N); gen = torch.Generator(device="cuda")
    gen.manual_seed(999); fs.sample(T=1.0, generator=gen, share_route=True, stop=stop); torch.cuda.synchronize()   # graph capture, not timed
    tries = 0
    while True:
        tries += 1; gen.manual_seed(seed)
        t0 = time.perf_counter()
        seq = fs.sample(T=1.0, generator=gen, share_route=True, stop=stop); torch.cuda.synchronize(); t1 = time.perf_counter()
        p = fmt.parse(seq[0].tolist()); wps, T = p["wps"], p["obj"]
        c = qz.dq_t(seq[:, fmt.det_start:fmt.det_start + 512] - fmt.OFF).clone(); c[:, KEEP:] = 0.0
        raws = basis.decode_t(c, 512).cpu().numpy(); t2 = time.perf_counter()
        if len(wps) >= 2 and T[0, 0] == 1 and T[1, 0] == 1: break          # want a key-door pair so every part shows
        seed += 1
    res = [guarantee_v2(raws[b], wps, T, D, cleanup_fn=cf) for b in range(N)]; t3 = time.perf_counter()
    shares = [r[2]["guarantee_share"] for r in res]; b = int(np.argmin(shares))
    raw = raws[b]; g, o, rec, walk = res[b]; s, t = rec["start"], rec["goal"]
    print(f"seed {seed}: candidate {b} of {N}, share {shares[b]:.3f}, checker {rec['checker_ok']}, pairs {rec['n_pairs']}")

    # ---------- files ----------
    toks = seq[b].tolist()
    info = dict(model="E3l seed 0 (small route-first transformer, 2.82M parameters, not a language model)", seed=seed,
                candidate=b, candidate_shares=[round(v, 4) for v in shares],
                face_token=p["face"], depth_token=p["depth"], waypoints=[list(map(int, w)) for w in wps],
                objects_from_model=T.tolist(), detail_tokens=[int(v) for v in (np.array(toks[fmt.det_start:fmt.det_start + KEEP]) - fmt.OFF)],
                n_tokens_sampled=stop, sequence=[int(v) for v in toks[:stop]],
                final_objects=dict(keys=o.keys, doors=o.doors, chests=o.chests, hazards=o.hazards),
                guarantee={k: (v if not isinstance(v, (np.generic,)) else v.item()) for k, v in rec.items()},
                witness_walk=[list(map(int, w)) for w in walk],
                timing_ms=dict(tokens_16_candidates=1000 * (t1 - t0), decode_16=1000 * (t2 - t1), guarantee_16_sequential=1000 * (t3 - t2)))
    json.dump(info, open(os.path.join(OUT, "one_dungeon.json"), "w"), indent=1, default=lambda x: x.item() if hasattr(x, "item") else list(x))
    np.savez_compressed(os.path.join(OUT, "one_dungeon.npz"), raw=raw, final=g, walk=np.array(walk))

    # ---------- figure ----------
    INK, MUTED = "#1f1f1e", "#6b6a65"
    fig = plt.figure(figsize=(18, 10.5)); gs = fig.add_gridspec(2, 4, height_ratios=[1.1, 1], hspace=0.12, wspace=0.08)
    # stage 1: route + objects, as the model wrote them (before any voxels)
    ax = fig.add_subplot(gs[0, 0], projection="3d"); W = np.array(wps)
    ax.plot(W[:, 2] + .5, W[:, 1] + .5, W[:, 0], color=render.COL["walk"], lw=1.6); ax.scatter(W[:, 2] + .5, W[:, 1] + .5, W[:, 0], s=8, color=render.COL["walk"])
    for slot in range(11):
        if T[slot, 0] != 1: continue
        col = render.COL["key"] if slot in (0, 2) else render.COL["door"] if slot in (1, 3) else render.COL["chest"] if slot < 7 else render.COL["fire"] if T[slot, 5] == 0 else render.COL["poison"]
        ax.scatter([T[slot, 3] + .5], [T[slot, 2] + .5], [T[slot, 1]], s=40, marker="o" if slot < 7 else "s", color=col if slot < 7 else "none", edgecolor="k" if slot < 7 else col, linewidth=0.4 if slot < 7 else 1.5)
    ax.view_init(30, -52); ax.set_xlim(0, D); ax.set_ylim(0, D); ax.set_zlim(0, D); ax.set_box_aspect((1, 1, 0.8))
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([]); ax.set_title(f"1. Route and objects\n({len(wps)} waypoints, sampled first)", fontsize=10)
    ax = fig.add_subplot(gs[0, 1], projection="3d"); render.render(raw, ax=ax); ax.set_title(f"2. Raw decode of {KEEP} tensor-train tokens\n(no repair; playable before: {rec['playable_before']})", fontsize=10)
    ax = fig.add_subplot(gs[0, 2], projection="3d"); render.render(g, s, t, walk, ax=ax, obj=o); ax.set_title("3. Final dungeon after the guarantee\n(blue line: checker's witness walk)", fontsize=10)
    ax = fig.add_subplot(gs[0, 3], projection="3d")
    ch = g != raw; m = render.floor_mask(g); cols = np.empty(g.shape, object); cols[m] = "#E2E8F0"
    add = ch & (g == AIR); rem = ch & (g != AIR); mm = m | rem; cols[rem] = "#eb6834"
    under = np.zeros_like(add); under[:-1] = add[1:]; cols[under & m] = "#2a78d6"
    ax.voxels(mm.transpose(2, 1, 0), facecolors=cols.transpose(2, 1, 0), edgecolor="#94A3B8", linewidth=0.1)
    ax.view_init(30, -52); ax.set_axis_off(); ax.set_xlim(0, D); ax.set_ylim(0, D); ax.set_zlim(0, D); ax.set_box_aspect((1, 1, 0.8))
    ax.set_title(f"4. What the guarantee changed\n{int(ch.sum())} cells = {100 * rec['guarantee_share']:.1f}% of open space", fontsize=10)
    ax.legend(handles=[Patch(color="#eb6834", label="filled with rock"), Patch(color="#2a78d6", label="floor under carved air")], loc="lower center", fontsize=8, frameon=False)
    # floor plans: every height that holds a real floor (>= 25 walkable cells)
    Wk = np.zeros(g.shape, bool)
    for z, y, x in zip(*np.nonzero(g == AIR)):
        Wk[z, y, x] = walkable(g, z, y, x)
    zs = [z for z in range(D) if Wk[z].sum() >= 25]
    walkz = {}
    for c in walk: walkz.setdefault(c[0], []).append(c)
    zs = zs[:5]; sub = gs[1, :].subgridspec(1, len(zs) + 1, wspace=0.06, width_ratios=[1] * len(zs) + [1.25])
    for i, z in enumerate(zs):
        ax = fig.add_subplot(sub[0, i])
        img = np.ones((D, D, 3)) * np.array([0.25, 0.25, 0.27])                      # rock
        open_ = g[z] == AIR; img[open_] = (0.55, 0.57, 0.60)                       # open air with nothing to stand on
        img[Wk[z]] = (0.89, 0.91, 0.94)                                            # walkable floor
        img[Wk[z] & (g[z - 1] == STAIR)] = (0.95, 0.55, 0.16)                      # standing on a stair
        ax.imshow(img, origin="lower", interpolation="nearest")
        cz = np.argwhere(ch[z]); ax.scatter(cz[:, 1], cz[:, 0], s=3, marker="x", color="#eb6834", lw=0.6)
        for seg in [walkz.get(z, [])]:
            if seg: P = np.array(seg); ax.plot(P[:, 2], P[:, 1], ".", color=render.COL["walk"], ms=3)
        for cells, key, mk in ((o.keys, "key", "D"), (o.doors, "door", "s"), (o.chests, "chest", "s")):
            for (cz_, y, x) in cells:
                if cz_ == z: ax.plot(x, y, mk, color=render.COL[key], ms=8, mec="k", mew=0.6)
        for hz, y, x, sz, typ in o.hazards:
            if hz == z: ax.add_patch(Rectangle((x - .5, y - .5), sz, sz, fill=False, ec=render.COL["fire" if typ == 0 else "poison"], lw=1.8))
        for pnt, key, mk in ((s, "start", "o"), (t, "goal", "*")):
            if pnt[0] == z: ax.plot(pnt[2], pnt[1], mk, color=render.COL[key], ms=11, mec="k", mew=0.6)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"height z = {z}: {int(Wk[z].sum())} floor cells", fontsize=9)
    # numbers panel
    ax = fig.add_subplot(sub[0, len(zs)]); ax.axis("off")
    kin = "yes" if rec["keys_in_order"] else "no"
    lines = [("Model", "E3l, seed 0"), ("Sampling seed", str(seed)), ("Tokens sampled", f"{stop} (route, objects, {KEEP} detail)"),
             ("Candidates", f"{N}, kept #{b}"), ("Guarantee share", f"{100 * rec['guarantee_share']:.1f}%  (worst of 16: {100 * max(shares):.1f}%)"),
             ("Cleanup share", f"{100 * rec['cleanup_share']:.1f}%"), ("Sealed cells", str(rec["seal_cells"])),
             ("Playable before", str(rec["playable_before"])), ("Checker", "pass" if rec["checker_ok"] else "FAIL: " + rec["checker_msg"]),
             ("Key-door pairs", f"{rec['n_pairs']}, keys in order: {kin}"),
             ("Doors needed", f"{sum(rec['door_necessary_after'])} of {len(rec['door_necessary_after'])}"),
             ("Chests / hazards", f"{len(o.chests)} / {len(o.hazards)}"), ("Witness walk", f"{rec['witness_len']} steps"),
             ("Open cells", str(rec["open_cells"])), ("Tokens, 16 cand.", f"{1000 * (t1 - t0):.0f} ms on GPU"),
             ("Guarantee, 16 cand.", f"{1000 * (t3 - t2):.0f} ms, one CPU core")]
    for k, (a, v) in enumerate(lines):
        ax.text(0.05, 1 - k * 0.062, a, fontsize=8.5, color=MUTED, transform=ax.transAxes, va="top")
        ax.text(0.47, 1 - k * 0.062, v, fontsize=8.5, color=INK, transform=ax.transAxes, va="top")
    leg = [Patch(color=(0.89, 0.91, 0.94), label="floor"), Patch(color=(0.95, 0.55, 0.16), label="stair"), Patch(color=(0.55, 0.57, 0.60), label="open drop"),
           Patch(color=(0.25, 0.25, 0.27), label="rock"), Patch(color=render.COL["walk"], label="witness walk"), Patch(color=render.COL["start"], label="start"),
           Patch(color=render.COL["goal"], label="goal"), Patch(color=render.COL["key"], label="key"), Patch(color=render.COL["door"], label="door"),
           Patch(color=render.COL["chest"], label="chest"), Patch(fill=False, ec=render.COL["fire"], lw=1.8, label="fire zone"),
           Patch(fill=False, ec=render.COL["poison"], lw=1.8, label="poison zone"), Patch(color="#eb6834", label="x = changed by guarantee")]
    fig.legend(handles=leg, loc="lower center", ncol=13, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, 0.03))
    fig.suptitle(f"One generated dungeon, every stage (32 x 32 x 32 voxels, seed {seed})", fontsize=13, y=0.95)
    fig.savefig(os.path.join(OUT, "one_dungeon.png"), dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig)

    # ---------- single-dungeon 3D viewer ----------
    vb = TTBasis.load(os.path.join(ROOT, "data", "viewer_basis_fit_on_train.pt"))
    sc = scene(g, s, t, o, walk, seed, vb, f"Generated dungeon, seed {seed} (final model)")
    js = json.dumps([sc], separators=(",", ":"))
    tpl = open(os.path.join(ROOT, "demo", "viewer_template.html"), encoding="utf-8").read()
    open(os.path.join(OUT, "one_dungeon_viewer.html"), "w", encoding="utf-8").write(tpl.replace("/*DATA*/", js.replace("</", "<\\/")))
    print("wrote", OUT)
