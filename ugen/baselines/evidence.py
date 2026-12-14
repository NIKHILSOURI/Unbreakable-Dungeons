"""Replay one saved proposal without loading a learned model or trusting its status."""
from hashlib import sha256
import json
import math

import numpy as np

from .. import checker, share_pool
from ..guarantee_v2 import table_to_objects, objects_to_table
from ..objects import shortest_path, door_necessary
from ..route import rebuild, tube, lock
from ..voxels import AIR, STAIR
from .benchmark import CLEANUP, air_key


def require(condition, what):
    if not condition:
        raise ValueError(what)


def valid_grid(g):
    return g.dtype == np.int8 and g.shape == (32, 32, 32) and AIR <= g.min() <= g.max() <= STAIR


def logical_hash(arrays, source):
    h = sha256(json.dumps(source, sort_keys=True, separators=(",", ":")).encode())
    for k, g in sorted(arrays.items()):
        h.update(f"{k}:{g.dtype.str}:{g.shape}:".encode())
        h.update(g.tobytes())
    return h.hexdigest()


def replay_saved(job):
    """Arguments are deliberately pickle-safe for spawn workers. Never unpickle result NPZs."""
    path, method, seed, ix, wps, obj, budget, full, copies = job
    with np.load(path, allow_pickle=False) as saved:
        meta = json.loads(saved["metadata"].item())
        arrays = {k: saved[k] for k in saved.files if k != "metadata"}
    require(len(meta["attempts"]) == 1 and set(meta["selected"]) == {"1"}, f"Wrong budget: {path}")
    record, selected = meta["attempts"][0], meta["selected"]["1"]
    status = record["status"]
    require(isinstance(record["checker_ok"], bool), f"Missing checker result: {path}")
    for k in ("draft_seconds", "repair_seconds"):
        require(math.isfinite(selected[k]) and selected[k] >= 0, f"Invalid elapsed time: {path}")
    source = meta["source"]
    row = dict(method=method, seed=seed, route=ix, status=status, generated=0, raw_reachable=0, passed=0,
               edited_voxels=None, repair_per_100=None, raw_air=None, final_air=None,
               input_pairs=len(table_to_objects(obj).keys), retained_pairs=None, necessary_pairs=None,
               exact_pairs=None, raw_copy=None, final_copy=None, witness_moves=None, route_errors=None,
               off_route_edits=None, lock_reachable=0, lock_edits=None,
               lock_gates_preserved=None, final_gates_preserved=None, lock_necessary_pairs=None,
               draft_seconds=selected["draft_seconds"],
               repair_seconds=selected["repair_seconds"], trace_sha256=logical_hash(arrays, source))
    if status != "passed":
        allowable = ({"contradiction", "work_limit"} if method.startswith("wfc")
                     else {"nonfinite_sample"} if method == "world_gan" else set())
        # A failed checker needs its own persisted invalid grid to inspect, never silently discard it.
        require(status in allowable and not arrays and not record["checker_ok"]
                and selected["attempt"] is None and not selected["generated"]
                and not selected["raw_playable_attempts"], f"Unauditable failure: {path} ({status})")
        return row
    require(set(arrays) == {"raw_1", "final_1", "objects_1", "walk_1", "hazard_off_1"},
            f"Missing or unexpected replay inputs: {path}")
    require(selected["generated"] == 1 and selected["attempt"] == 0
            and all(selected.get(k) == v for k, v in record.items()), f"Invalid selection: {path}")
    raw, final = arrays["raw_1"], arrays["final_1"]
    require(valid_grid(raw) and valid_grid(final), f"Invalid voxel grid: {path}")
    table, disabled, positions = (arrays[k + "_1"] for k in ("objects", "hazard_off", "walk"))
    require(table.dtype == np.int16 and table.shape == (11, 6)
            and all(a.dtype == np.int16 and a.ndim == 2 and a.shape[1] == 3 for a in (positions, disabled)),
            f"Invalid object or witness format: {path}")
    initial, placed = table_to_objects(obj), table_to_objects(table)
    require(np.array_equal(objects_to_table(placed), table), f"Noncanonical object slots: {path}")
    placed.hazard_off = set(map(tuple, disabled.tolist()))
    require(sorted(placed.hazard_off) == list(map(tuple, disabled.tolist()))
            and placed.hazard_off <= initial.hazard_cells(), f"Invalid hazard exclusions: {path}")
    trajectory = list(map(tuple, positions.tolist()))
    plan, _ = rebuild(wps, 32)
    start, goal = plan[0], plan[-1]
    raw_walk = shortest_path(raw, initial, start, goal)
    raw_ok = raw_walk is not None
    if raw_ok:
        require(checker.replay(raw, start, goal, raw_walk, initial.keys, initial.doors,
                               initial.chests, initial.hazard_cells())[0], f"Raw path rejected: {path}")
    ok, reason = checker.replay(final, start, goal, trajectory, placed.keys, placed.doors,
                                placed.chests, placed.hazard_cells())
    require(ok and record["checker_ok"] and record["checker_message"] == reason,
            f"Final independent replay failed: {path}: {reason}")
    # Paired ablation: carve the target walk into *this* raw grid, with all
    # requested objects at their original positions; no cleanup, sealing or removal.
    carved = lock(raw, plan)
    minimal_walk = shortest_path(carved, initial, start, goal)
    lock_ok = minimal_walk is not None
    if lock_ok:
        require(checker.replay(carved, start, goal, minimal_walk, initial.keys, initial.doors,
                               initial.chests, initial.hazard_cells())[0], f"Carved path rejected: {path}")
    lock_required = sum(door_necessary(carved, initial, start, goal, i)
                        for i in range(len(initial.doors))) if lock_ok else 0
    necessary = sum(door_necessary(final, placed, start, goal, i) for i in range(len(placed.doors)))
    exact = len(set(zip(initial.keys, initial.doors)) & set(zip(placed.keys, placed.doors)))
    delta = raw != final
    edits, air = int(delta.sum()), int((final == AIR).sum())
    raw_air = int((raw == AIR).sum())
    share = edits / max(air, 1)
    req = tube(plan)
    outside = edits - sum(bool(delta[cell]) for cell in req)
    errors = sum(bool(raw[cell] == AIR) != (kind == AIR) for cell, kind in req.items())
    if method == "wfc_route":
        require(errors == 0, f"Constraint pins changed: {path}")
    require(raw_ok == record["raw_playable"] == bool(selected["raw_playable_attempts"])
            and edits == record["edits"] and raw_air == record["raw_air"] and air == record["final_air"]
            and math.isclose(record["repair_share"], share, rel_tol=1e-12)
            and record["witness_moves"] == len(trajectory) - 1
            and record["input_pairs"] == len(initial.keys) and record["retained_pairs"] == len(placed.keys)
            and (selected["raw_copy"], selected["final_copy"]) == copies,
            f"Metadata does not describe saved geometry, objects or walk: {path}")
    if full:
        g, obj2, record2, walk2 = share_pool.full((raw, wps, obj, 32, CLEANUP, budget))
        require(record2["checker_ok"] and np.array_equal(g, final)
                and np.array_equal(objects_to_table(obj2), table) and obj2.hazard_off == placed.hazard_off
                and np.array_equal(positions, walk2)
                and all(record2[k] == record[k] for k in ("cleanup_changed", "keys_moved", "doors_dropped")),
                f"Nonreproducible repair: {path}")
    row.update(generated=1, raw_reachable=int(raw_ok), passed=1, edited_voxels=edits,
               repair_per_100=100 * share, raw_air=raw_air, final_air=air, retained_pairs=len(placed.doors),
               necessary_pairs=necessary, exact_pairs=exact, raw_copy=int(copies[0]), final_copy=int(copies[1]),
               witness_moves=len(trajectory) - 1, route_errors=errors, off_route_edits=outside,
               lock_reachable=int(lock_ok), lock_edits=int(np.count_nonzero(carved != raw)),
               lock_gates_preserved=int(lock_ok and lock_required == len(initial.doors)) if initial.doors else None,
               final_gates_preserved=int(necessary == len(initial.doors)) if initial.doors else None,
               lock_necessary_pairs=lock_required)
    return row

