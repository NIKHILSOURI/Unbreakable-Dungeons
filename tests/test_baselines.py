import numpy as np
import pytest
import torch

from ugen.baselines.benchmark import (
    Draft, air_key, exclusive_run, load_result, rank_library, route_result, save_result, summarize,
)
from ugen.baselines.wfc import OverlappingWFC, pattern_counts
from ugen.baselines.world_gan import WorldGAN
from ugen.voxels import AIR, SOLID, STAIR


def test_retrieval_ties_accept_either_support():
    library = np.full((4, 2, 2, 2), SOLID, dtype=np.int8)
    library[1:, 0, 0, 0] = AIR
    library[2, 1, 0, 0] = STAIR
    library[3, 1, 0, 0] = AIR
    pins = {(0, 0, 0): AIR, (1, 0, 0): SOLID}
    assert rank_library(library, pins).tolist() == [1, 2, 0, 3]


def test_wfc_overlap_and_route_pins():
    example = np.full((4, 4, 4), SOLID, dtype=np.int8)
    example[2:] = AIR
    example[1, 1, 1] = STAIR
    counts = pattern_counts(example[None])
    assert counts.sum() == 27
    model = OverlappingWFC(counts)
    pins = {(2, 2, 2): AIR, (1, 2, 2): SOLID}
    grid, status = model.sample(4, np.random.default_rng(5), pins)
    assert status == "generated"
    assert not np.any((pattern_counts(grid[None]) > 0) & (counts == 0))
    assert grid[2, 2, 2] == AIR and grid[1, 2, 2] in (SOLID, STAIR)
    same, _ = model.sample(4, np.random.default_rng(5), pins)
    np.testing.assert_array_equal(same, grid)


def test_wfc_reports_distinct_failure_modes():
    model = OverlappingWFC(pattern_counts(np.full((1, 3, 3, 3), SOLID, dtype=np.int8)))
    rng = np.random.default_rng(0)
    assert model.sample(3, rng, {(1, 1, 1): AIR}) == (None, "contradiction")
    assert model.sample(3, rng, max_checks=0) == (None, "work_limit")


def test_budget_counts_failed_attempt_and_retains_first_order(tmp_path):
    rock = np.full((32, 32, 32), SOLID, dtype=np.int8)
    objects = np.full((11, 6), -1, dtype=np.int16)
    objects[:, 0] = 0
    slots = []

    def propose(begin, end):
        slots.append((begin, end))
        return [Draft(rock) if i in (1, 2) else Draft(None, "contradiction") for i in range(begin, end)]

    row, samples = route_result(propose, [(1, 5, 5), (1, 5, 10)], objects, 16, {air_key(rock)})
    assert slots == [(0, 1), (1, 16)]
    assert row["selected"]["1"]["attempt"] is None
    assert row["selected"]["16"]["attempt"] == 1
    assert len(row["attempts"]) == 16
    assert row["selected"]["16"]["raw_copy"]
    assert not row["selected"]["16"]["final_copy"]
    summary = summarize({0: row}, {0: row})
    assert summary["1"]["completion_rate"] == 0
    assert summary["16"]["generated_rate"] == 2 / 16
    assert summary["16"]["paired_with_tt"] == 1
    assert summary["16"]["mean_repair_delta_vs_tt"] == 0
    path = tmp_path / "route.npz"
    save_result(path, row, samples)
    assert load_result(path) == row


def test_output_lock_releases_when_closed(tmp_path):
    path = tmp_path / "run.lock"
    with exclusive_run(path):
        with pytest.raises(RuntimeError, match="Cannot acquire"):
            with exclusive_run(path):
                pytest.fail("Second writer acquired the run lock")
    with exclusive_run(path):
        assert path.exists()


def test_world_gan_checkpoint_round_trip(tmp_path, monkeypatch):
    grid = np.full((8, 8, 8), SOLID, dtype=np.int8)
    grid[2:5, 2:5, 2:5] = AIR
    options = dict(width=2, steps=1, inner_steps=1, embedding_steps=2)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        path = tmp_path / "model.pt"
        fit_scale = WorldGAN._fit_scale

        def interrupt_after_two(model, finest, scale_index, seed, log):
            if scale_index == 2:
                raise InterruptedError("simulated interruption")
            fit_scale(model, finest, scale_index, seed, log)

        with monkeypatch.context() as patch:
            patch.setattr(WorldGAN, "_fit_scale", interrupt_after_two)
            with pytest.raises(InterruptedError, match="simulated interruption"):
                WorldGAN.fit(grid, path, 5, "cpu", options)
        state = torch.load(path, map_location="cpu", weights_only=True)
        assert len(state["generators"]) == 2
        model = WorldGAN.fit(grid, path, 5, "cpu", options)
        assert len(model.generators) == 4
        sample = model.sample(7)
        assert sample.shape == grid.shape and sample.dtype == np.int8
        assert set(np.unique(sample)) <= {AIR, SOLID}
        reloaded = WorldGAN.fit(grid, path, 5, "cpu", options)
        np.testing.assert_array_equal(reloaded.sample(7), sample)
        fresh = WorldGAN.fit(grid, tmp_path / "fresh.pt", 5, "cpu", options)
        np.testing.assert_array_equal(fresh.sample(7), sample)
        with pytest.raises(ValueError, match="settings do not match"):
            WorldGAN.fit(grid, path, 6, "cpu", options)
    finally:
        torch.set_num_threads(previous_threads)


def test_cpu_random_training_codes_keep_order_and_reuse_duplicates(monkeypatch):
    import sys
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from e_baselines import TTDrafts
    from types import SimpleNamespace
    seen = []
    def encode(grids):
        seen.extend(grids.tolist())
        return grids[:, None] * 2
    sampler = TTDrafts.__new__(TTDrafts)
    sampler._null_grids = np.array([8, 5, 1, 3])
    sampler._null_rows = np.array([3, 1, 2])
    sampler._null_cache = {}
    sampler.basis = SimpleNamespace(encode=encode)
    sampler.quantizer = SimpleNamespace(q=lambda x:x+1)
    np.testing.assert_equal(sampler.null_codes([1, 1, 0]).ravel(), [11, 11, 7])
    np.testing.assert_equal(sampler.null_codes([0, 2, 1]).ravel(), [7, 3, 11])
    assert seen == [3, 5, 1]


def test_parallel_wfc_single_route_matches_first_slot():
    from ugen.baselines.wfc import evaluate_single_job, sample_task
    # One observed pattern gives a deterministic draft; compare all non-timing fields.
    grid=np.full((1,3,3,3),SOLID,dtype=np.int8)
    job=(pattern_counts(grid).tobytes(), 1., 123, None, 8_000_000)
    waypoints=[(1,5,5),(1,5,10)]
    objects=np.full((11,6),-1,dtype=np.int16);objects[:,0]=0
    ix,row,samples=evaluate_single_job((71,job,waypoints,objects))
    def propose(begin,end):
        raw,status=sample_task(job)
        return [Draft(raw,status)]
    direct,expected=route_result(propose,waypoints,objects,1,set())
    assert ix==71
    for k in ('attempt','checker_ok','raw_playable','edits','repair_share','final_air','doors_dropped'):
        assert row['selected']['1'][k]==direct['selected']['1'][k]
    for k in expected:np.testing.assert_array_equal(samples[k],expected[k])


def test_summary_pairs_same_route_and_seed_and_bootstraps_by_route(monkeypatch):
    from pathlib import Path
    import sys
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from report_paired_baselines import aggregates
    rows=[]
    for s in (0,1,2):
        for r in (1,2):
            for label,share in [('tt',0.2),('other',0.4 if r==1 else 0.1)]:
                rows.append(dict(method=label,seed=s,route=r,budget=1,passed=True,
                    repair_share=share,raw_reachable_attempts=0,generated=1,edited_voxels=10,
                    raw_air=10,final_air=20,doors_dropped=0))
    out=aggregates(rows)['other']['1']['paired_difference_pp']
    assert out['route_clusters']==2 and out['complete_seed_pairs']==6
    assert out['method_minus_tt']==pytest.approx(5)
    assert out['bootstrap_95']==pytest.approx([-10,20])
