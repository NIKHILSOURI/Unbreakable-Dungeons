"""Paper figures from logged results (spec 12). Skips any figure whose results are missing.
Colours: categorical slots in fixed order (blue = ours / TT, orange = random-detail null / PCA, aqua = third series),
validated with the dataviz palette checker; every line is also direct-labelled. Output: results/figures/*.png (300 dpi).
python -u make_figures.py"""
import os, glob, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import ROOT

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
RAMP = ["#86b6ef", "#2a78d6", "#104281"]                      # ordinal blue steps 250 / 450 / 650
INK, MUTED, GRID = "#1f1f1e", "#6b6a65", "#e4e3df"
OUT = os.path.join(ROOT, "results", "figures"); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 5})


def latest(pattern):
    f = sorted(glob.glob(os.path.join(ROOT, "results", pattern)))
    return json.load(open(f[-1])) if f else None


def label_end(ax, x, y, text, color):
    ax.annotate(text, (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=INK)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig); print("wrote", name)


def f6_rate_distortion():
    m = latest("e2_rd/*/metrics.json")
    if not m: return
    rows = m["rows"]; fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, key, lab in ((axs[0], "iou", "open-space IoU (higher is better)"), (axs[1], "lock_share", "lock share, real route (lower is better)")):
        for kind, color in (("TT", BLUE), ("PCA", ORANGE)):
            pts = {}
            for r in rows:
                if r["kind"] != kind: continue
                if kind == "TT" and r["cols"] != min(r["R"], 512): continue          # TT: M = R (capped at 512)
                pts.setdefault(r["numbers"], []).append(r[key])
            x = np.array(sorted(pts)); y = np.array([np.mean(pts[v]) for v in x])
            ax.plot(x, y, "-o", color=color, label="tensor train (TT)" if kind == "TT" else "dense PCA")
        ax.set_xscale("log"); ax.set_xlabel("numbers stored in the basis"); ax.set_ylabel(lab)
    axs[0].legend(loc="upper left"); fig.subplots_adjust(wspace=0.35)
    fig.suptitle("E2: the same quality needs 5-18x fewer numbers with the tensor-train basis (32³, 3 fit sets)", fontsize=9, color=INK)
    save(fig, "F6_rate_distortion.png")


def f7_best_of_n():
    fig, ax = plt.subplots(figsize=(4.2, 3.0)); any_ = False
    for stage, ls in (("before", "--"), ("after", "-")):
        acc = {}
        for s in (0, 1, 2):
            m = latest(f"e6_bestofn_{stage}_s{s}/*/metrics.json")
            if not m: continue
            pr = m[f"seed{s}_connect_k128"]["per_route"]
            for k, v in pr.items(): acc.setdefault(k, []).extend(v)
        if not acc: continue
        any_ = True; Ns = [1, 4, 16, 64]
        for kind, color in (("model", BLUE), ("null", ORANGE)):
            y = [100 * np.mean(acc[f"{kind}_N{n}"]) for n in Ns]
            ax.plot(Ns, y, ls, marker="o", color=color, label=f"{'model' if kind == 'model' else 'random detail'}, {stage} self-training")
    if not any_: plt.close(fig); return
    ax.set_xscale("log", base=2); ax.set_xticks([1, 4, 16, 64]); ax.set_xticklabels(["1", "4", "16", "64"])
    ax.set_xlabel("N detail versions (best kept by real share)"); ax.set_ylabel("guarantee share (%)")
    ax.set_title("E6: best of N, model vs same-N random detail (3 seeds, 300 routes)", fontsize=9, color=INK)
    ax.legend(loc="upper right", fontsize=7)
    save(fig, "F7_share_vs_N.png")


def f4_steps():
    steps = [250, 500, 1000, 2000, 3000, 4000, 6000, 8000]; M, Nl = {n: [] for n in (1, 16)}, {n: [] for n in (1, 16)}
    for s in (0, 1, 2):
        m = latest(f"e4_steps_s{s}/*/metrics.json")
        if not m: continue
        for n in (1, 16):
            row_m, row_n = [], []
            for st in steps:
                k = f"seed{s}_step{st}_connect_k128" if st != 8000 else f"seed{s}_connect_k128"
                if k not in m: break
                row_m.append(100 * m[k]["cascade"][f"model_N{n}"]["guarantee_share"]); row_n.append(100 * m[k]["cascade"][f"null_N{n}"]["guarantee_share"])
            if len(row_m) == len(steps): M[n].append(row_m); Nl[n].append(row_n)
    if not M[1]: return
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=False)
    for ax, n in zip(axs, (1, 16)):
        for arr, color, name in ((M[n], BLUE, "model"), (Nl[n], ORANGE, "random detail (same run)")):
            a = np.array(arr); mu = a.mean(0)
            ax.plot(steps, mu, "-o", color=color, label=name)
            if len(a) > 1: ax.fill_between(steps, a.min(0), a.max(0), color=color, alpha=0.15, lw=0)
        ax.set_xscale("log"); ax.set_xticks(steps); ax.set_xticklabels([str(x) if x in (250, 1000, 2000, 4000, 8000) else "" for x in steps])
        ax.minorticks_off(); ax.set_xlabel("training steps"); ax.set_ylabel("guarantee share (%)"); ax.set_title(f"N = {n}", fontsize=9, color=INK)
    fig.suptitle(f"E4: guarantee share during training (band = range over {len(M[1])} seeds), no self-training", fontsize=9, color=INK, y=1.04)
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.16)); fig.subplots_adjust(wspace=0.3)
    save(fig, "F4_share_vs_steps.png")


def f5_ladder():
    m = latest("e5_ladder/*/metrics.json")
    if not m or "summary" not in m: return
    S = m["summary"]
    order = [("B2_real_pair", "real pair (own detail)"), ("ours_selftrained", "ours, self-trained"), ("ours_base", "ours, before self-training"),
             ("B1_random_detail", "random real detail"), ("B3_no_route", "no-route transformer"), ("B4_pca_tokenizer", "PCA tokenizer")]
    fig, axs = plt.subplots(1, 2, figsize=(7.8, 2.6)); fig.subplots_adjust(wspace=0.9)
    for ax, n in zip(axs, (1, 16)):
        names = [(lab, S[f"{k}_N{n}"]["mean"] * 100 if f"{k}_N{n}" in S else None) for k, lab in order]
        y = np.arange(len(names))[::-1]
        ax.barh(y, [v or 0 for _, v in names], color=[BLUE if "ours" in lab else "#9aa3ad" for lab, _ in names], height=0.6)
        for yi, (lab, v) in zip(y, names): ax.annotate("one detail only" if v is None else f"{v:.1f}", (v or 0, yi), xytext=(3, 0), textcoords="offset points", va="center", fontsize=8, color=MUTED if v is None else INK)
        ax.set_yticks(y); ax.set_yticklabels([lab for lab, _ in names]); ax.set_xlabel("guarantee share (%), lower is better"); ax.set_title(f"N = {n}", fontsize=9, color=INK)
        ax.grid(axis="y", visible=False)
    fig.suptitle("E5: who built it? Same real routes and objects for every row (3 seeds x 100 routes)", fontsize=9, color=INK, y=1.04)
    save(fig, "F5_ladder.png")


def f9_f10_bonds():
    m = latest("e10_bonds/*/metrics.json")
    if not m or "truncation" not in m: return
    fig, ax = plt.subplots(figsize=(4.0, 2.8))
    for (name, color, lab) in (("dungeons", BLUE, "dungeons"), ("smooth", AQUA, "smooth blobs"), ("noise", ORANGE, "noise")):
        y = m["spectra"][name]["rank_for_99"][:5]; x = np.arange(1, len(y) + 1)
        ax.plot(x, y, "-o", color=color); label_end(ax, x, y, lab, color)
    ax.set_yscale("log"); ax.set_xticks(range(1, 6)); ax.set_xlabel("bond (coarse -> fine)"); ax.set_ylabel("rank for 99% of energy")
    ax.set_title("E10: dungeons need far less rank than noise", fontsize=9, color=INK); save(fig, "F9_bond_spectra.png")
    T = m["truncation"]; fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, key, lab in ((axs[0], "layout", "layout error (4³ open fraction)"), (axs[1], "tpkl", "detail error (tile-pattern KL)")):
        for r, color in zip((4, 16, 64), RAMP):
            pts = [(t["bond"] + 1, t[key]) for t in T if t["rank"] == r]
            if not pts: continue
            x, y = zip(*pts); ax.plot(x, y, "-o", color=color); label_end(ax, x, y, f"rank {r}", color)
        ax.axhline(m["full"][key], color=MUTED, lw=1, ls=":"); ax.set_xticks(range(1, 6)); ax.set_xlabel("truncated bond"); ax.set_ylabel(lab)
    fig.suptitle("E10: cutting one bond (others full); dotted = full basis", fontsize=9, color=INK); save(fig, "F10_bond_truncation.png")


def f3_f8_renders():
    from ugen import render
    from export_viewer import obj_from_table
    files = sorted(glob.glob(os.path.join(ROOT, "results", "e3l_eval_s*", "*", "generated_*connect_k128.npz")))
    lv = []
    for f in files:
        d = np.load(f, allow_pickle=True)
        for i in range(4): lv.append((d["G"][i], tuple(d["S"][i]), tuple(d["T"][i]), None, obj_from_table(d["OBJ"][i])))
    if lv:
        render.grid(lv[:12], os.path.join(OUT, "F3_generated_grid.png"), cols=4, titles=[""] * len(lv[:12]), dpi=300); print("wrote F3_generated_grid.png")
    f = sorted(glob.glob(os.path.join(ROOT, "results", "e9_endless", "*", "chain0_ours.npz")))
    if f:
        G = np.load(f[-1])["G"][:8]
        render.grid([(g, None, None, None, None) for g in G], os.path.join(OUT, "F8_endless_chain.png"), cols=8,
                    titles=[f"chunk {i + 1}" for i in range(len(G))], dpi=200); print("wrote F8_endless_chain.png")


def f6b_scaling():
    m = latest("e12_scaling/*/metrics.json")
    if not m: return
    rows = [r for r in m["rows"] if r.get("fits")]; Ds = sorted({r["D"] for r in rows})
    fig, axs = plt.subplots(1, len(Ds), figsize=(2.2 * len(Ds), 2.6), sharey=True)
    for ax, D in zip(axs, Ds):
        for kind, color, name in (("TT", BLUE, "tensor train"), ("PCA", ORANGE, "dense PCA")):
            pts = sorted((r["numbers"], r["iou"], r["peak_mb"]) for r in rows if r["D"] == D and r["kind"] == kind)
            x, y, pk = zip(*pts); ax.plot(x, y, "-o", color=color, label=name)
            for xi, yi, p in zip(x, y, pk):
                if p > 6144: ax.annotate("over 6 GB", (xi, yi), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7, color=INK)
        ax.set_xscale("log"); ax.set_title(f"{D}³", fontsize=9, color=INK); ax.set_xlabel("numbers stored")
    axs[0].set_ylabel("open-space IoU"); axs[0].legend(loc="upper left", fontsize=7)
    fig.suptitle("E12: TT keeps its lead as resolution grows (PCA basis size grows with D³)", fontsize=9, color=INK, y=1.04)
    save(fig, "F6b_scaling.png")


if __name__ == "__main__":
    for fn in (f6b_scaling, f6_rate_distortion, f7_best_of_n, f4_steps, f5_ladder, f9_f10_bonds, f3_f8_renders):
        try: fn()
        except Exception as e: print(fn.__name__, "failed:", repr(e))
