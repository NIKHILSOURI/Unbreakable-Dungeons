import os, sys
import numpy as np
from scipy import ndimage
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from ugen.voxels import AIR, SOLID, STAIR
from ugen import route, validator, generator
from ugen.cleanup import make_cleanup
from ugen.metrics import level_stats, feature_gap

KEYS = ["air_frac", "walk_frac", "air_components", "air_specks", "floating_solid", "reach_frac", "junctions", "dead_ends"]


def noise_grid(rng, p_air=0.55):
    g = np.where(rng.random((32, 32, 32)) < p_air, AIR, SOLID).astype(np.int8); g[0] = SOLID; return g


def test_cleanup_keeps_guarantee():
    rng = np.random.default_rng(0); clean = make_cleanup(specks=True, debris=True, prune=True); n = 0
    while n < 150:
        w = [tuple(int(v) for v in rng.integers(0, 32, 3)) for _ in range(rng.integers(2, 5))]
        p, _ = route.rebuild(w)
        if route.overlaps(p): continue
        g = clean(noise_grid(rng), p); g = route.lock(g, p)
        assert validator.playable(g, p[0], p[-1]); n += 1


def test_connect_keeps_guarantee():
    rng = np.random.default_rng(3); clean = make_cleanup(specks=True, debris=True, prune=True, connect=True); n = 0
    while n < 150:
        w = [tuple(int(v) for v in rng.integers(0, 32, 3)) for _ in range(rng.integers(2, 5))]
        p, _ = route.rebuild(w)
        if route.overlaps(p): continue
        g = route.lock(clean(noise_grid(rng, 0.35), p), p)
        assert validator.playable(g, p[0], p[-1]); n += 1


def test_cleanup_removes_junk():
    rng = np.random.default_rng(1); g = noise_grid(rng, 0.2); p, _ = route.rebuild([(1, 3, 3), (1, 3, 20)])
    c = route.lock(make_cleanup(specks=True, debris=True, prune=True)(g, p), p)
    lab, k = ndimage.label(c == AIR, ndimage.generate_binary_structure(3, 1))
    assert k == 1                                    # after the carve, all open space is one piece connected to the route


def fixtures(real):
    rock = np.full((32, 32, 32), SOLID, np.int8); out = []
    for g, s, t in real:
        r = rock.copy(); r[s[0]:s[0] + 2, s[1], s[2]] = AIR; r[t[0]:t[0] + 2, t[1], t[2]] = AIR; out.append((r, s))
    return out


def test_metric_sanity():
    real = generator.sample_v1(40, 11); ref = [level_stats(g, s) for g, s, t in real[:20]]
    hold = [level_stats(g, s) for g, s, t in real[20:]]
    rock = [level_stats(g, s) for g, s in fixtures(real[20:])]
    gap_hold = feature_gap(ref, hold, KEYS)["mean"]; gap_rock = feature_gap(ref, rock, KEYS)["mean"]
    assert gap_rock > 5 * gap_hold, (gap_rock, gap_hold)
