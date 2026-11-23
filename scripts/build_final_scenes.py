"""Rebuild the 3D viewer data from the latest E3l evaluation runs: 6 final-model dungeons per seed (connect, 128 detail
tokens, best of 16 by real share, full guarantee) plus 2 real dungeons for comparison.
Writes demo/scenes_final.json and demo/dungeon_viewer.html.  python -u build_final_scenes.py"""
import os, re, glob, json, subprocess, sys
import numpy as np
from common import ROOT
from ugen.qtt import TTBasis
from export_viewer import scene, obj_from_table

if __name__ == "__main__":
    basis = TTBasis.load(os.path.join(ROOT, "data", "viewer_basis_fit_on_train.pt")); scenes = []
    for s in (0, 1, 2):
        f = sorted(glob.glob(os.path.join(ROOT, "results", f"e3l_eval_s{s}", "*", "generated_*connect_k128.npz")))[-1]
        d = dict(np.load(f, allow_pickle=True))
        for i in range(6):
            m = re.search(r"guarantee ([0-9.]+%)", str(d["TITLE"][i])) if "TITLE" in d else None
            title = f"Final model, seed {s} #{i + 1} (128 detail tokens, connect, best of 16" + (f", guarantee {m.group(1)})" if m else ")")
            scenes.append(scene(d["G"][i], tuple(d["S"][i]), tuple(d["T"][i]), obj_from_table(d["OBJ"][i]), list(d["WALK"][i]),
                                100 * s + i, basis, title))
    te = dict(np.load(os.path.join(ROOT, "data", "v2_test.npz"), allow_pickle=True))
    idx = [i for i in range(len(te["G"])) if te["OBJ"][i][:, 0].sum() >= 3][:2]
    for k, i in enumerate(idx):
        scenes.append(scene(te["G"][i], tuple(te["S"][i]), tuple(te["T"][i]), obj_from_table(te["OBJ"][i]), list(te["WALK"][i]), i, basis,
                            f"Real dungeon from the data set (for comparison) {k + 1}"))
    out = os.path.join(ROOT, "demo", "scenes_final.json"); json.dump(scenes, open(out, "w"), separators=(",", ":"))
    print("wrote", out, len(scenes), "scenes")
    subprocess.run([sys.executable, os.path.join(ROOT, "demo", "build_viewer.py"), out, os.path.join(ROOT, "demo", "dungeon_viewer.html")], check=True)
