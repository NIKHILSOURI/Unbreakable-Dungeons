import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from ugen.guarantee_v2 import guarantee_v2, objects_to_table
from ugen import guarantee_v2 as gv2, guarantee_timed as gt
from ugen.guarantee_timed import guarantee_timed
from ugen.cleanup import make_cleanup
from ugen.objects import Objects
from test_guarantee_v2 import noise, rand_cell


def test_timed_copy_matches_guarantee():
    """The timed copy (E15) must give exactly the guarantee's output, with and without connect cleanup."""
    # fix_dead_space stops joining after a 0.15 s budget, so outputs depend on CPU speed; lift it in both copies
    old = gv2.fix_dead_space.__defaults__; gv2.fix_dead_space.__defaults__ = gt.fix_dead_space.__defaults__ = (6, 64, 1e9)
    rng = np.random.default_rng(3); cf = make_cleanup(specks=True, debris=True, prune=True, connect=True)
    for it in range(30):
        wps = [rand_cell(rng) for _ in range(rng.integers(2, 6))]
        o = Objects(keys=[rand_cell(rng)], doors=[rand_cell(rng)], chests=[rand_cell(rng) for _ in range(2)],
                    hazards=[(*rand_cell(rng), 4, 0)])
        raw = noise(rng); T = objects_to_table(o); c = cf if it % 2 else None
        a = guarantee_v2(raw, wps, T, cleanup_fn=c); b = guarantee_timed(raw, wps, T, cleanup_fn=c)
        assert (a[0] == b[0]).all() and a[3] == b[3]
        assert {k: v for k, v in a[2].items() if k != "ms"} == {k: v for k, v in b[2].items() if k != "ms"}
        assert sum(b[4].values()) <= b[2]["ms"] / 1000 + 1e-3 and {"route", "lock", "dead_space", "checker"} <= set(b[4])
    gv2.fix_dead_space.__defaults__ = gt.fix_dead_space.__defaults__ = old
