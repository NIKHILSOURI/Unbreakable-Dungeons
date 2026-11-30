"""E17: convert Dream-Cubed human maps to our level format and write leave-one-map-out folds (fixed seeds).
python -u make_dreamcubed_data.py [chunks_tried_per_map=1500]
-> data/dreamcubed_<map>.npz (all usable levels of one map) and data/dreamcubed_f<k>_train.npz / _test.npz, where fold k
holds out map k (MAPS order in ugen/dreamcubed.py) as test (at most 1000 levels) and trains on the other five.
Same arrays as make_v2_data.py (G, S, T, OBJ, WALK, FLOORS) plus SRC (chunk index within its map). Never commit these."""
import sys, os, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ugen.dreamcubed import MAPS, sample_map
from make_v2_data import obj_table

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def work(args):
    m, n = args
    return m, sample_map(m, n, 17000 + MAPS.index(m))


def arrays(L):
    return dict(G=np.stack([lv["grid"] for lv in L]), S=np.array([lv["start"] for lv in L]), T=np.array([lv["goal"] for lv in L]),
                OBJ=np.stack([obj_table(lv["obj"]) for lv in L]), WALK=np.array([lv["walk"] for lv in L], dtype=object),
                FLOORS=np.array([lv["floors"] for lv in L]), SRC=np.array([lv["src"] for lv in L]))


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1500; t0 = time.time()
    with Pool(len(MAPS)) as p:
        per = dict(p.map(work, [(m, n) for m in MAPS]))
    for m in MAPS:
        np.savez_compressed(os.path.join(DATA, f"dreamcubed_{m}.npz"), **arrays(per[m]))
        print(f"{m}: {len(per[m])} usable of {n} chunks tried", flush=True)
    rng = np.random.default_rng(0)
    for k, m in enumerate(MAPS):
        tr = [lv for mm in MAPS if mm != m for lv in per[mm]]; tr = [tr[i] for i in rng.permutation(len(tr))]
        te = per[m]; te = [te[i] for i in rng.permutation(len(te))[:1000]]
        np.savez_compressed(os.path.join(DATA, f"dreamcubed_f{k}_train.npz"), **arrays(tr))
        np.savez_compressed(os.path.join(DATA, f"dreamcubed_f{k}_test.npz"), **arrays(te))
        print(f"fold {k} (test {m}): train {len(tr)}, test {len(te)}", flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)
