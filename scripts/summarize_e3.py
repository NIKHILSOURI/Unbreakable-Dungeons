"""Aggregate a 3-seed experiment (one run directory per seed): mean +- sd of guarantee share per condition, the
per-seed paired Wilcoxon results, and a pooled paired test over all routes of all seeds (300 pairs).
python summarize_e3.py <exp prefix, e.g. e3h_fixed> [eval names, e.g. plain,connect]"""
import sys, os, glob, json
import numpy as np
from scipy.stats import wilcoxon
from common import ROOT

pre = sys.argv[1]; names = sys.argv[2].split(",") if len(sys.argv) > 2 else ["plain", "connect"]
runs = {}
for s in (0, 1, 2):
    ds = sorted(glob.glob(os.path.join(ROOT, "results", f"{pre}_s{s}", "*", "metrics.json")))
    for f in reversed(ds):
        m = json.load(open(f))
        if any(k.startswith(f"seed{s}_") and not k.startswith(f"seed{s}_base") and k != f"seed{s}_selftrain" for k in m):
            runs[s] = m; break
print(f"# {pre}: seeds {sorted(runs)}\n")
for stage in ("base_", ""):
    print(f"## {'Before self-training' if stage else 'After self-training'}\n")
    print("| Condition | Model | Null | Model better on (routes) | Per-seed p | Pooled p (all routes) |\n|---|---|---|---|---|---|")
    for nm in names:
        for n in (1, 16):
            mod, nul, ps, wins, A, B = [], [], [], [], [], []
            for s, m in sorted(runs.items()):
                k = f"seed{s}_{stage}{nm}"
                if k not in m: continue
                pr = m[k]["per_route"]; a, b = np.array(pr[f"model_N{n}"]), np.array(pr[f"null_N{n}"])
                mod.append(a.mean()); nul.append(b.mean()); ps.append(m[k]["paired"][f"N{n}"]["p_wilcoxon"]); wins.append((a < b).mean())
                A += list(a); B += list(b)
            if not mod: continue
            pp = wilcoxon(A, B).pvalue
            print(f"| {nm} N={n} | {np.mean(mod):.1%} ± {np.std(mod):.1%} | {np.mean(nul):.1%} ± {np.std(nul):.1%} | "
                  f"{np.mean(wins):.0%} | {', '.join(f'{p:.3g}' for p in ps)} | {pp:.2g}, n={len(A)} ({'model' if np.mean(A) < np.mean(B) else 'null'} lower) |")
    print()
print("## Quality (model, best of 16) and self-training\n")
for s, m in sorted(runs.items()):
    for nm in names:
        for stage in ("base_", ""):
            k = f"seed{s}_{stage}{nm}"
            if k in m:
                q = m[k]["quality"]
                print(f"- seed {s} {stage or 'self-trained '}{nm}: pockets {q['air_components']:.2f}, feature gap {q['feature_gap']:.1f}, reachable {q['reach_frac']:.2f}")
    st = m.get(f"seed{s}_selftrain")
    if st: print(f"- seed {s} self-train: kept {st['kept']} of {st['sampled']}, threshold {st['thr']:.3f}, {st['minutes']:.1f} min")
