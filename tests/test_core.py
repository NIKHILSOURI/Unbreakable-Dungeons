import os, sys, importlib
import numpy as np, pytest, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from ugen.voxels import AIR, SOLID, STAIR
from ugen import generator, validator, route, qtt, validator_gpu

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def pilot():
    os.environ["DSIZE"] = "32"; p = os.path.join(ROOT, "pilot_code")
    if p not in sys.path: sys.path.insert(0, p)
    return importlib.import_module("skel")


def noise_grid(rng, D=32, p_air=0.55):
    g = np.where(rng.random((D, D, D)) < p_air, AIR, SOLID).astype(np.int8)
    g[rng.random((D, D, D)) < 0.05] = STAIR; return g


def test_generator_matches_pilot():
    sk = pilot(); a = generator.sample_v1(8, 1); b = sk.sample(8, 1)
    for (g1, s1, t1), (g2, s2, t2) in zip(a, b):
        assert (g1 == g2).all() and tuple(s1) == tuple(s2) and tuple(t1) == tuple(t2)


def test_route_matches_pilot():
    sk = pilot(); rng = np.random.default_rng(0)
    for _ in range(300):
        w = [tuple(int(v) for v in rng.integers(0, 32, 3)) for _ in range(rng.integers(2, 6))]
        p1, e1 = route.rebuild(w); p2, e2 = sk.rebuild(w); assert p1 == p2 and e1 == e2
        g = noise_grid(rng); assert (route.lock(g, p1) == sk.lock(g, p2)).all()


def test_validator_matches_pilot():
    sk = pilot(); rng = np.random.default_rng(1)
    for _ in range(200):
        g = noise_grid(rng, p_air=0.7); s = tuple(int(v) for v in rng.integers(1, 30, 3)); t = tuple(int(v) for v in rng.integers(1, 30, 3))
        assert validator.playable(g, s, t) == sk.playable(g, s, t)


def test_validator_cases():
    g = np.full((32, 32, 32), SOLID, np.int8); g[1:3, 5, 2:10] = AIR       # flat corridor at z=1
    assert validator.playable(g, (1, 5, 2), (1, 5, 9))
    g2 = g.copy(); g2[1:3, 5, 6] = SOLID; assert not validator.playable(g2, (1, 5, 2), (1, 5, 9))   # wall
    g3 = g.copy(); g3[1:4, 5, 10] = AIR; g3[1, 5, 10] = STAIR; g3[2:4, 5, 10] = AIR; g3[3, 5, 9] = AIR
    # step up from (1,5,9) onto stair top (2,5,10) needs head room at (3,5,9)
    assert validator.playable(g3, (1, 5, 2), (2, 5, 10))
    g4 = g3.copy(); g4[3, 5, 9] = SOLID; assert not validator.playable(g4, (1, 5, 2), (2, 5, 10))


def test_quantics_roundtrip():
    rng = np.random.default_rng(2); G = torch.as_tensor(np.stack([noise_grid(rng) for _ in range(3)]), device=DEV)
    X = qtt.to_qtt_t(G); back = qtt.from_logits_t(X, 32); assert (back == G).all()
    assert np.allclose(X[0].cpu().numpy(), qtt.to_qtt(G[0].cpu().numpy()))


def test_basis_orthonormal_and_index():
    lv = [g for g, _, _ in generator.sample_v1(60, 3)]
    b = qtt.TTBasis.fit(lambda: [np.stack(lv[:30]), np.stack(lv[30:])], 32, [8, 32, 64, 64, 64, 32], device=DEV)
    L = b.L(); I = L.T @ L; assert torch.allclose(I, torch.eye(L.shape[1], device=DEV), atol=1e-3)
    b2 = qtt.TTBasis.fit(lambda: [np.stack(lv)], 32, [8, 32, 64, 64, 64, 32], device=DEV)    # streaming == one batch
    assert torch.allclose(b.L().abs(), b2.L().abs(), atol=1e-3)
    idx = qtt.qtt_index(32); x = qtt.to_qtt(lv[0]); z, y, xx = 5, 7, 9
    assert x[idx[z, y, xx, lv[0][z, y, xx]]] == 1.0


def test_rebuild_fuzz():
    rng = np.random.default_rng(3)
    for _ in range(2000):
        w = [tuple(int(v) for v in rng.integers(0, 32, 3)) for _ in range(rng.integers(2, 8))]
        p, _ = route.rebuild(w)
        for a, b in zip(p[:-1], p[1:]):
            d = np.subtract(b, a); assert abs(d[1]) + abs(d[2]) == 1 and abs(d[0]) <= 1
        assert all(1 <= c[0] <= 29 and 0 <= c[1] < 32 and 0 <= c[2] < 32 for c in p)
        last = (int(np.clip(w[-1][0], 1, 29)), w[-1][1], w[-1][2]); assert p[-1] == last


def test_lock_guarantee():
    rng = np.random.default_rng(4); n = 0
    while n < 400:
        w = [tuple(int(v) for v in rng.integers(0, 32, 3)) for _ in range(rng.integers(2, 6))]
        p, _ = route.rebuild(w)
        if route.overlaps(p): continue
        g = route.lock(noise_grid(rng), p); assert validator.playable(g, p[0], p[-1]); n += 1


@pytest.mark.parametrize("n", [1500])
def test_repair_guarantee(n):
    rng = np.random.default_rng(5)
    for _ in range(n):
        s = tuple(int(v) for v in (rng.integers(1, 30), rng.integers(0, 32), rng.integers(0, 32)))
        t = tuple(int(v) for v in (rng.integers(1, 30), rng.integers(0, 32), rng.integers(0, 32)))
        if s == t: continue
        s, t, _ = route.separate(s, t); g, p = route.repair(noise_grid(rng), s, t)
        assert p is not None and validator.playable(g, s, t)


def test_gpu_validator_matches_cpu():
    rng = np.random.default_rng(6); gs, ss, ts = [], [], []
    for i in range(300):
        g = noise_grid(rng, p_air=0.6 + 0.3 * rng.random()); s = tuple(int(v) for v in (rng.integers(1, 30), rng.integers(0, 32), rng.integers(0, 32)))
        t = tuple(int(v) for v in (rng.integers(1, 30), rng.integers(0, 32), rng.integers(0, 32)))
        if i % 3 == 0:                                                          # make some playable via a locked route
            p, _ = route.rebuild([s, t]); g = route.lock(g, p); t = p[-1]
        gs.append(g); ss.append(s); ts.append(t)
    for g, s, t in generator.sample_v1(50, 9): gs.append(g); ss.append(s); ts.append(t)
    G = torch.as_tensor(np.stack(gs), device=DEV)
    got = validator_gpu.playable(G, torch.tensor(ss, device=DEV), torch.tensor(ts, device=DEV)).cpu().numpy()
    exp = np.array([validator.playable(g, s, t) for g, s, t in zip(gs, ss, ts)])
    assert (got == exp).all() and exp.sum() > 50
