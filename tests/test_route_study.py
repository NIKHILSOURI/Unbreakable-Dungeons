"""Regression tests for the paired CPU study. No trained weights or network needed."""
from pathlib import Path
import sys

import numpy as np
import pytest

from ugen.baselines.benchmark import Draft, rank_library, route_mask, route_result, save_result
from ugen.baselines.evidence import replay_saved

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from study_design import search_choices, stream, without_overlap
from verify_study import paired, summarize, write_frozen


def fixture(tmp_path):
    # A route and a parallel corridor. A path exists even if the requested door is shut.
    raw = np.ones((32, 32, 32), np.int8)
    raw[1:3, 5:7, 5:12] = 0
    objs = np.full((11, 6), -1, dtype=np.int16)
    objs[:, 0] = 0
    objs[0, :4] = (1, 1, 5, 6)
    objs[1, :4] = (1, 1, 5, 8)
    objs[7] = (1, 1, 5, 9, 2, 0)
    wps = [(1, 5, 5), (1, 5, 11)]
    row, samples = route_result(lambda a, b: [Draft(raw)], wps, objs, 1, set(), join_attempts=4)
    row["source"] = {"test": True}
    path = tmp_path / "test.npz"
    save_result(path, row, samples)
    return (path, "tt", 0, 0, wps, objs, 4, True, (False, False)), row, samples


def test_final_walk_replayed_including_disabled_hazards(tmp_path):
    job, row, samples = fixture(tmp_path)
    assert samples["hazard_off_1"].size
    assert replay_saved(job)["passed"] == 1
    # Replacing the saved checker bit is insufficient: the actual replay must pass.
    samples["walk_1"][1] = (1, 5, 10)
    save_result(job[0], row, samples)
    with pytest.raises(ValueError, match="Final independent replay failed"):
        replay_saved(job)


def test_reject_mismatched_object_or_measurements(tmp_path):
    job, row, samples = fixture(tmp_path)
    row["selected"]["1"]["edits"] += 1
    save_result(job[0], row, samples)
    with pytest.raises(ValueError, match="selection"):
        replay_saved(job)
    row["selected"]["1"]["edits"] -= 1
    del samples["objects_1"]
    save_result(job[0], row, samples)
    with pytest.raises(ValueError, match="replay inputs"):
        replay_saved(job)


def test_branch_separates_door_necessity_from_reachability(tmp_path):
    job, row, samples = fixture(tmp_path)
    objs = job[5].copy()
    objs[7] = (0, -1, -1, -1, -1, -1)
    raw = samples["raw_1"]
    data, new = route_result(lambda a, b: [Draft(raw)], job[4], objs, 1, set(), join_attempts=4)
    data["source"] = {}
    save_result(job[0], data, new)
    result = replay_saved((*job[:5], objs, *job[6:]))
    assert result["raw_reachable"] == result["lock_reachable"] == result["passed"] == 1
    assert result["lock_gates_preserved"] == 0
    assert result["final_gates_preserved"] == 1


def test_failure_is_not_a_zero_edit_completion(tmp_path):
    job, _, _ = fixture(tmp_path)
    row, arrays = route_result(lambda a, b: [Draft(None, "contradiction")], job[4], job[5], 1, set())
    row["source"] = {}
    save_result(job[0], row, arrays)
    r = replay_saved((job[0], "wfc_one_example", *job[2:]))
    assert r["generated"] == r["passed"] == 0 and r["repair_per_100"] is None
    with pytest.raises(ValueError, match="failure"):
        replay_saved(job)


def test_search_matches_nested_stable_library_ranking():
    g = np.random.default_rng(21).integers(0, 3, size=(32, 8, 8, 8), dtype=np.int8)
    wps = [(1, 5, 1), (1, 5, 6)]
    order = np.random.default_rng(stream(1, 42, 1)).permutation(len(g))
    choices = search_choices(g, 1, 42, wps)
    for key, size in [("random_raw", 1), ("retrieval_16", 16), ("retrieval", len(g))]:
        best = rank_library(g[order[:size]], route_mask(wps, 32))[0]
        assert choices[key] == order[best]


def test_route_bootstrap_keeps_draws_together_and_refuses_gaps():
    rows = [
        dict(method=m, route=i, seed=s, passed=1, cost=0 if m == "b" else x + s)
        for i, x in [(51, 2), (55, -4)] for m in ("a", "b") for s in range(3)
    ]
    effect = paired(rows, "a", "b", "cost")
    assert effect["mean"] == 0 and effect["interval95"] == [-3, 3] and effect["routes"] == 2
    for invalid in [rows[1:], rows + rows[:1], rows[2:] + [rows[0]]]:
        with pytest.raises(ValueError):
            paired(invalid, "a", "b", "cost")
    with pytest.raises(ValueError, match="Missing"):
        summarize(rows, [51, 55])


def test_split_rejects_same_path_or_air_mask_under_another_id(monkeypatch):
    import study_design
    def path(i):
        return [(1, 1 + i // 25, 1 + i % 25), (1, 1 + i // 25, 2 + i % 25)]
    def grid(i):
        g = np.ones((32, 32, 32), dtype=np.int8)
        g.ravel()[i] = 0
        return g
    source = dict(WALK=[path(i) for i in range(106)], G=[grid(i) for i in range(106)])
    train = dict(WALK=[path(100)], G=[grid(101)])
    val = dict(WALK=[path(102)], G=[grid(103)])
    rows = [(i, path(i), np.zeros((11, 6))) for i in range(106)]
    monkeypatch.setattr(study_design, "eligible_rows", lambda _: rows)
    cfg = dict(pilot_ids=[], cohort_seed=10, routes=2)
    accepted, _ = without_overlap(source, train, val, cfg)
    assert {x["index"] for x in accepted} == {104, 105}
    with pytest.raises(ValueError, match="Not enough"):
        without_overlap(source, train, val, {**cfg, "pilot_ids": [104]})


def test_frozen_outputs_are_never_silently_replaced(tmp_path):
    path = tmp_path / "summary.json"
    write_frozen(path, b"passed")
    write_frozen(path, b"passed")
    with pytest.raises(ValueError, match="Derived file changed"):
        write_frozen(path, b"modified")
    assert path.read_bytes() == b"passed"


def test_short_plan_loses_gate_even_when_walk_replays(tmp_path):
    # The existing snapping rule drops the pair when fewer than seven
    # positions are supplied. Metrics count the missing pair from final objects.
    job, _, samples = fixture(tmp_path)
    wps = [(1, 5, 5), (1, 5, 10)]
    data, new = route_result(lambda a, b: [Draft(samples["raw_1"])], wps, job[5], 1, set(),
                             join_attempts=4)
    data["source"] = {}
    save_result(job[0], data, new)
    r = replay_saved((*job[:4], wps, *job[5:]))
    assert r["passed"] and r["input_pairs"] == 1 and r["retained_pairs"] == 0
    assert r["final_gates_preserved"] == 0


def test_reject_unobserved_wfc_neighbourhood():
    from check_route_sources import observed_only
    from ugen.baselines.wfc import pattern_counts
    g = np.ones((8, 8, 8), dtype=np.int8)
    counts = pattern_counts(g[None])
    assert observed_only(g, counts)
    g[1, 2, 3] = 0
    assert not observed_only(g, counts)


def test_legacy_partial_pairs_do_not_get_confidence_interval():
    from report_paired_baselines import aggregates
    rows = [dict(method=m, seed=s, route=44, budget=1, passed=not (m == "test" and s == 2),
                 raw_reachable_attempts=0, generated=1, repair_share=.1, edited_voxels=10,
                 raw_air=90, final_air=100, doors_dropped=0) for m in ("tt", "test") for s in range(3)]
    summary = aggregates(rows)
    assert summary["test"]["1"]["passed"] == 2
    assert "paired_difference_pp" not in summary["test"]["1"]
    assert summary["tt"]["1"]["paired_difference_pp"]["complete_seed_pairs"] == 3

def test_complete_table_is_never_mixed_with_new_draws(tmp_path):
    from route_report import may_resume
    assert may_resume(tmp_path)
    (tmp_path / "report").mkdir()
    (tmp_path / "report/rows.csv").write_text("frozen")
    with pytest.raises(ValueError, match="frozen results"):
        may_resume(tmp_path)
    assert not (tmp_path / "seed0").exists()


def test_gate_contrast_keeps_complete_routes_and_marks_failures(monkeypatch):
    import route_report
    monkeypatch.setattr(route_report, "METHODS", ("tt", "tt_mismatch", "missing"))
    rows = [dict(method=m, route=i, seed=s, input_pairs=1, passed=int(not (m == "missing" and i == 1 and s == 1)),
                 lock_gates_preserved=int(i == 1), final_gates_preserved=1)
            for m in route_report.METHODS for i in (0, 1) for s in range(3)]
    n, grouped = route_report.gates(rows)
    assert n == 2 and grouped["tt"]["gained"] == 3 and grouped["tt"]["lost"] == 0
    assert grouped["tt"]["carved_histogram"] == [1, 0, 0, 1]
    assert grouped["tt"]["full_minus_carve_percentage_points"]["mean"] == 50
    assert "interval95" not in grouped["tt_mismatch"]["full_minus_carve_percentage_points"]
    assert "status" in grouped["missing"]
    with pytest.raises(ValueError, match="Unpaired"):
        route_report.gates(rows[1:])
