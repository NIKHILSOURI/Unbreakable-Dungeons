"""E9 seam reference: what does the seam score (tile-pattern KL between 16-wide seam windows and chunk interiors, as in
e9_endless.py) look like for real seams? Uses the long-mode test chunks (data/chunklong_test.npz): consecutive chunks of
one long dungeon, rotated back to travel +x.
- real cut seams: consecutive chunk pairs of the same dungeon;
- fake seams: random pairs of chunks from different dungeons, joined at x (what a seam with no continuity scores).
Groups of 99 seams and 100 interiors, as in one 100-chunk chain, so the numbers compare with the chain means.
Also reads the chain results of every E9 endless run and prints them next to the references.
python -u e9_seams.py"""
import os, glob, json
import numpy as np
from common import Run, ROOT
from e9_endless import window_pair, hist, skl

if __name__ == "__main__":
    run = Run("e9_seams", {}); rng = np.random.default_rng(0)
    d = dict(np.load(os.path.join(ROOT, "data", "chunklong_test.npz"), allow_pickle=True))
    G = [np.rot90(g, -int(k), axes=(1, 2)) for g, k in zip(d["G"], d["ROT"])]
    by = {}
    for i, (l, j) in enumerate(zip(d["LID"], d["IDX"])): by.setdefault(int(l), {})[int(j)] = i
    pairs = [(m[j], m[j + 1]) for m in by.values() for j in sorted(m) if j + 1 in m]
    inner = [G[i][:, :, 8:24] for i in range(len(G))]
    def groups(seams, k=99):
        idx = rng.permutation(len(seams)); out = []
        for a in range(0, len(idx) - k + 1, k):
            S = [seams[i] for i in idx[a:a + k]]; I = [inner[i] for i in rng.choice(len(inner), 100, replace=False)]
            out.append(skl(hist(S), hist(I)))
        return out
    real = groups([window_pair(G[a], G[b], "+x") for a, b in pairs])
    lid = np.array([int(l) for l in d["LID"]]); fake_pairs = []
    while len(fake_pairs) < len(pairs):
        a, b = rng.integers(len(G), size=2)
        if lid[a] != lid[b]: fake_pairs.append((a, b))
    fake = groups([window_pair(G[a], G[b], "+x") for a, b in fake_pairs])
    run.metrics.update(n_real_seams=len(pairs), real_seam_tpkl=float(np.mean(real)), real_sd=float(np.std(real)),
                       fake_seam_tpkl=float(np.mean(fake)), fake_sd=float(np.std(fake)), groups=len(real))
    run.log(f"real cut seams: {len(pairs)} seams, {len(real)} groups of 99: TPKL {np.mean(real):.4f} (sd {np.std(real):.4f})")
    run.log(f"fake seams (chunks of different dungeons): TPKL {np.mean(fake):.4f} (sd {np.std(fake):.4f})")
    chains = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "results", "e9_endless", "*", "metrics.json"))):
        import yaml
        m = json.load(open(f)); cfg = yaml.safe_load(open(os.path.join(os.path.dirname(f), "config.yaml"))) or {}
        for mode, s in m.get("summary", {}).items():
            chains[f"{os.path.basename(os.path.dirname(f))} {'/'.join(str(cfg.get('model', '?')).replace(chr(92), '/').split('/')[-3:-1])} {mode}"] = round(s["seam_tpkl"], 4)
    run.metrics["chains"] = chains; run.save()
    for k, v in chains.items(): run.log(f"chain run {k}: seam TPKL {v}")
    run.log("done", run.dir)
