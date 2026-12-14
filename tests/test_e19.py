"""The full-budget runner must use the same targets and preserve failed slots."""
from pathlib import Path
import numpy as np
import pytest


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import e19_baselines
    return e19_baselines


def test_prompts_and_noise(runner):
    class Recorder:
        def sample(self, wp, obj, n, seed):
            return [(wp, obj, seed)]
    routes = [(31, [1], 'a'), (44, [2], 'b')]
    def call(method):
        return runner.draw(method, 1, 1, routes, Recorder(), None, None, None)
    real, a = call('tt')
    shifted, b = call('tt_mismatch')
    assert real[:2] == ([2], 'b') and shifted[:2] == ([1], 'a')
    assert real[2] == shifted[2] and (a['prefix_route'], b['prefix_route']) == (44,31)


def test_no_imputed_success(runner):
    rows = [dict(method='wfc', passed=0, input_pairs=1)]
    assert runner.totals(rows)['wfc']['edits'] is None
    rows.append(dict(method='wfc', passed=1, input_pairs=1, raw_reachable=0, edited_voxels=40,
                     lock_gates_preserved=0, final_gates_preserved=1))
    assert runner.totals(rows)['wfc'] == dict(attempts=2, completed=1, raw=0, gated_attempts=2, gated_completed=1,
                                             carve=0, full=1, edits=40)


def test_retrieval_budget(runner):
    library = np.ones((32,32,32,32),np.int8)
    for i in range(32): library[i,1:3,2,:i+1] = 0
    routes = [(102, [(1,2,1), (1,2,30)], None)]
    chosen = [runner.draw(m, 2, 0, routes, None, library, None, None)[1]['library_index']
              for m in ('random_raw','retrieval_16','retrieval')]
    assert min(30,chosen[0]) <= min(30,chosen[1]) <= min(30,chosen[2]) == 30
