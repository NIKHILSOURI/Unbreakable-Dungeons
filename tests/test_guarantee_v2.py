import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from ugen.voxels import AIR, SOLID, STAIR
from ugen.route import waypoints, rebuild, lock
from ugen.guarantee_v2 import guarantee_v2, overlaps_v2, objects_to_table
from ugen.objects import Objects
from ugen import checker


def noise(rng, p=0.5):
    g = np.where(rng.random((32, 32, 32)) < p, AIR, SOLID).astype(np.int8); g[rng.random(g.shape) < 0.04] = STAIR; return g


def rand_cell(rng):
    return (int(rng.integers(1, 30)), int(rng.integers(0, 32)), int(rng.integers(0, 32)))


def test_objects_guarantee_on_noise():
    rng = np.random.default_rng(0); fails = []
    for it in range(120):
        wps = [rand_cell(rng) for _ in range(rng.integers(2, 6))]
        o = Objects(keys=[rand_cell(rng) for _ in range(2)], doors=[rand_cell(rng) for _ in range(2)],
                    chests=[rand_cell(rng) for _ in range(3)],
                    hazards=[(*rand_cell(rng), int(rng.choice([2, 4, 6, 8])), int(rng.integers(2))) for _ in range(4)])
        npairs = int(rng.integers(0, 3)); o.keys, o.doors = o.keys[:npairs], o.doors[:npairs]
        g, ob, rec, walk = guarantee_v2(noise(rng), wps, objects_to_table(o))
        if not (rec["playable_final"] and rec["checker_ok"] and rec["keys_in_order"]): fails.append((it, rec["checker_msg"]))
    assert not fails, fails[:5]


def test_lock_with_revisits():
    rng = np.random.default_rng(1); n = 0
    while n < 300:
        w = [rand_cell(rng) for _ in range(rng.integers(2, 5))]; p, _ = rebuild(w)
        k = int(rng.integers(1, len(p))); p = p + p[-2:-k - 1:-1] if len(p) > 2 else p      # walk back over part of the route
        if overlaps_v2(p): continue
        g = lock(noise(rng), p); ok, why = checker.replay(g, p[0], p[-1], p); assert ok, why; n += 1


def test_real_levels_need_little():
    d = np.load(os.path.join(ROOT, "data", "v2_test.npz"), allow_pickle=True); shares = []
    for i in range(25):
        g = d["G"][i]; walk = [tuple(c) for c in d["WALK"][i]]
        sp = {tuple(int(v) for v in d["OBJ"][i][j, 1:4]) for j in range(4) if d["OBJ"][i][j, 0] == 1}
        wp = waypoints(walk); wp = [c for c in walk if c in set(wp) or c in sp]
        out, ob, rec, wk = guarantee_v2(g, wp, d["OBJ"][i])
        assert rec["playable_final"] and rec["checker_ok"] and rec["keys_in_order"], rec
        shares.append(rec["guarantee_share"])
    assert np.mean(shares) < 0.02, np.mean(shares)


def test_no_unreachable_floor():
    """Every walkable cell of a guaranteed level is reachable from the start (chests and hazards stand on reachable
    floor, so they are ignored here), on sparse noise grids that start with many sealed-off pockets."""
    from ugen.cleanup import _walk_mask
    from ugen.objects import reachable
    rng = np.random.default_rng(3); bad = []
    for it in range(30):
        wps = [rand_cell(rng) for _ in range(rng.integers(2, 5))]
        o = Objects(keys=[rand_cell(rng)], doors=[rand_cell(rng)]) if rng.random() < 0.5 else Objects()
        g, ob, rec, walk = guarantee_v2(noise(rng, p=0.15), wps, objects_to_table(o))
        R = reachable(g, Objects(keys=ob.keys, doors=ob.doors), rec["start"]); W = _walk_mask(g)
        lost = int(W.sum()) - sum(1 for c in R if W[c])
        if lost or not rec["checker_ok"]: bad.append((it, lost, rec["checker_msg"]))
    assert not bad, bad[:5]
