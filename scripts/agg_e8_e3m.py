"""Aggregate the 23 Nov reruns: E8 after the chest fix (latest e8_objects_s*) and E3m (final model on fresh routes)."""
import json, glob, os
import numpy as np
from scipy.stats import wilcoxon
from common import ROOT
def last(p): f = sorted(glob.glob(os.path.join(ROOT, "results", p, "*", "metrics.json"))); return json.load(open(f[-1])) if f else None
tot = {}
for s in (0, 1, 2):
    m = last(f"e8_objects_s{s}")[f"seed{s}_connect_k128"]["cascade"]["model_N16"]
    for k, v in m["e8"].items(): tot[k] = tot.get(k, 0) + v
    for k in ("chest_moved", "seal_cells", "guarantee_share"): tot.setdefault("_" + k, []).append(m.get(k, float("nan")))
print("E8:", json.dumps({k: (round(v, 3) if not isinstance(v, list) else [round(x, 4) for x in v]) for k, v in tot.items()}))
a, b = [], []
for s in (0, 1, 2):
    m = last(f"e3m_fresh_s{s}")
    if m is None: continue
    r = m[f"seed{s}_connect_k128"]
    print(f"E3m seed {s}:", {k: round(100 * v["guarantee_share"], 1) for k, v in r["cascade"].items()}, {k: f"{v['p_wilcoxon']:.1e}" for k, v in r["paired"].items()})
    for n in (1, 16):
        a.append((n, r["per_route"][f"model_N{n}"])); b.append((n, r["per_route"][f"null_N{n}"]))
for n in (1, 16):
    x = np.concatenate([v for k, v in a if k == n]); y = np.concatenate([v for k, v in b if k == n])
    if len(x): print(f"E3m pooled N{n}: model {100 * x.mean():.1f}% null {100 * y.mean():.1f}% routes {len(x)} p={wilcoxon(x, y).pvalue:.1e} model better on {(x < y).mean():.0%}")
