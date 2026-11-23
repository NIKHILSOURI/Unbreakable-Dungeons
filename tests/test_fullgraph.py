import os, sys
import numpy as np, torch, pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from ugen.tokens_v2 import SeqV2, V
from ugen.model import LevelTransformer, SIZES
from ugen.fullgraph import FullGraphSampler, dyn_mask

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_dyn_mask_matches_step_mask():
    fmt = SeqV2(NW=32, M=16); g = torch.Generator().manual_seed(0); n = 64
    for i in range(fmt.L):
        st = dict(padded=torch.rand(n, generator=g) < 0.5, absent=torch.rand(n, generator=g) < 0.5,
                  pair_present=torch.rand(n, 4, generator=g) < 0.5)
        ref = fmt.step_mask(i, st)
        new = dyn_mask(fmt, i, dict(padded=st["padded"], absent=st["absent"], pp=st["pair_present"]), n, "cpu")
        new = torch.zeros(n, V, dtype=torch.bool) if new is None else new
        assert torch.equal(ref, new), (i, fmt.kinds[i])


def test_real_sequences_are_valid():
    """Every real training sequence must be allowed by the format's static and dynamic rules."""
    from ugen.route import waypoints
    f = os.path.join(ROOT, "data", "v2_val.npz")
    if not os.path.exists(f): pytest.skip("needs data/v2_val.npz")
    d = np.load(f, allow_pickle=True); fmt = SeqV2(NW=32, M=8); rows = []
    for i in range(60):
        T = d["OBJ"][i]; walk = [tuple(int(v) for v in c) for c in d["WALK"][i]]
        wp = set(waypoints(walk)); sp = {tuple(int(v) for v in T[j, 1:4]) for j in range(4) if T[j, 0] == 1}
        w = [c for c in walk if c in wp or c in sp]
        if len(w) <= 32: rows.append(fmt.build(w, T, np.zeros(8, int)))
    assert len(rows) >= 50 and valid(fmt, torch.tensor(rows))


def valid(fmt, seq):
    """Every token allowed by the static table and by the dynamic rules given the tokens before it."""
    st = fmt.new_state(len(seq), seq.device)
    for i in range(fmt.L):
        t = seq[:, i]
        assert bool(torch.as_tensor(fmt.allowed, device=seq.device)[i, t].all()), i
        assert not bool(fmt.step_mask(i, st).gather(1, t[:, None]).any()), i
        fmt.step_mask(i, st, t)
    return True


@cuda
def test_graph_equals_eager_and_valid():
    fmt = SeqV2(NW=32, M=64); torch.manual_seed(0)
    m = LevelTransformer(fmt.V, fmt.L, **SIZES["S"]).cuda()
    for share in (False, True):
        fs = FullGraphSampler(m, fmt, 8); gen = torch.Generator(device="cuda"); gen.manual_seed(1)
        a = fs.sample(T=1.0, generator=gen, share_route=share)            # graph (noise drawn now)
        b = fs.sample_eager(T=1.0, share_route=share, noise=False)        # same noise, no graph
        assert torch.equal(a, b)
        assert valid(fmt, a)
        if share: assert (a[:, :fmt.det_start] == a[:1, :fmt.det_start]).all()
    pre = a[:, :fmt.det_start]; c = fs.sample(T=1.0, prefix=pre, generator=gen)
    assert torch.equal(c[:, :fmt.det_start], pre) and valid(fmt, c)


@cuda
def test_early_stop_is_prefix_of_full_run():
    """stop=k generates exactly the first k tokens of the full run (same noise) and zeros after them."""
    fmt = SeqV2(NW=32, M=64); torch.manual_seed(0)
    m = LevelTransformer(fmt.V, fmt.L, **SIZES["S"]).cuda()
    fs = FullGraphSampler(m, fmt, 8); gen = torch.Generator(device="cuda"); gen.manual_seed(3)
    full = fs.sample(T=1.0, generator=gen, share_route=True)
    k = fmt.det_start + 16
    short = fs.sample(T=1.0, share_route=True, noise=False, stop=k)
    assert torch.equal(short[:, :k], full[:, :k]) and not short[:, k:].any()
    pre = full[:, :fmt.det_start]; s2 = fs.sample(T=1.0, prefix=pre, noise=False, stop=k)
    assert torch.equal(s2[:, :fmt.det_start], pre) and not s2[:, k:].any()


@cuda
def test_gumbel_matches_softmax():
    """Gumbel-max draws follow softmax(logits): check the first free token's frequencies against the model."""
    fmt = SeqV2(NW=32, M=8); torch.manual_seed(0); n = 2048
    m = LevelTransformer(fmt.V, fmt.L, **SIZES["S"]).cuda()
    fs = FullGraphSampler(m, fmt, n); gen = torch.Generator(device="cuda"); gen.manual_seed(2)
    s = fs.sample(T=1.0, generator=gen)
    with torch.no_grad():
        x = torch.full((1, 1), fmt.BOS, device="cuda"); lg = m(x)[0, 0] + fs.static[0]
    p = torch.softmax(lg, -1).cpu().numpy(); f = np.bincount(s[:, 0].cpu().numpy(), minlength=V) / n
    assert np.abs(p - f).max() < 0.03
