"""Build the v2 standalone dataset in parallel. Fixed seeds: each worker chunk has its own seed, so the set is
reproducible.  python -u make_v2_data.py train 20000 / val 1000 / test 1000
E16 environments: add the environment name, e.g. `make_v2_data.py train 20000 caves` -> data/caves_train.npz.

Saved per split (data/v2_<split>.npz): G (n,32,32,32) int8, S, T (n,3), OBJ (n,11,6) object table with slots
KEY1, DOOR1, KEY2, DOOR2, CHEST x3, HAZARD x4 and columns (present, z, y, x, size, type), WALK (object array of
witness walks), FLOORS."""
import sys, os, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ugen.generator_v2 import sample_v2
from ugen.generator_env import sample_env

SPLIT_SEED = {"train": 100, "val": 200, "test": 300}
ENV_SEED = {"v2": 0, "caves": 10 ** 8, "towers": 2 * 10 ** 8}
CHUNK = 250


def obj_table(o):
    T = np.full((11, 6), -1, np.int16); T[:, 0] = 0
    slots = [(0, o.keys[0] if len(o.keys) > 0 else None), (1, o.doors[0] if len(o.doors) > 0 else None),
             (2, o.keys[1] if len(o.keys) > 1 else None), (3, o.doors[1] if len(o.doors) > 1 else None)]
    slots += [(4 + i, c) for i, c in enumerate(o.chests[:3])]
    for j, c in slots:
        if c is not None: T[j] = (1, c[0], c[1], c[2], -1, -1)
    for i, (z, y, x, s, typ) in enumerate(o.hazards[:4]): T[7 + i] = (1, z, y, x, s, typ)
    return T


def work(args):
    seed, n, env = args
    return sample_v2(n, seed) if env == "v2" else sample_env(env, n, seed)


if __name__ == "__main__":
    split, n = sys.argv[1], int(sys.argv[2]); env = sys.argv[3] if len(sys.argv) > 3 else "v2"; t0 = time.time()
    jobs = [(ENV_SEED[env] + SPLIT_SEED[split] * 100000 + k, min(CHUNK, n - k * CHUNK), env) for k in range((n + CHUNK - 1) // CHUNK)]
    with Pool(max(1, (os.cpu_count() or 2) - 2)) as p:
        parts = p.map(work, jobs)
    L = [lv for part in parts for lv in part]
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", f"{env}_{split}.npz")
    np.savez_compressed(out, G=np.stack([lv["grid"] for lv in L]), S=np.array([lv["start"] for lv in L]),
                        T=np.array([lv["goal"] for lv in L]), OBJ=np.stack([obj_table(lv["obj"]) for lv in L]),
                        WALK=np.array([lv["walk"] for lv in L], dtype=object), FLOORS=np.array([lv["floors"] for lv in L]))
    print(f"{split}: {len(L)} levels in {time.time() - t0:.0f}s -> {out}", flush=True)
