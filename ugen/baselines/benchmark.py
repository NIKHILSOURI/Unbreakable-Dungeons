"""Selection and reporting shared by the standalone baseline experiment."""

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from time import perf_counter

import numpy as np

from .. import share_pool
from ..guarantee_v2 import objects_to_table
from ..route import rebuild, tube
from ..voxels import AIR, STAIR


CLEANUP = dict(specks=True, debris=True, prune=True, connect=True)
BUDGETS = (1, 16)


@dataclass
class Draft:
    grid: np.ndarray | None
    status: str = "generated"


def route_mask(waypoints, size):
    return tube(rebuild(waypoints, size)[0])


def rank_library(library, requirements):
    positions = tuple(np.asarray(list(requirements)).T)
    need_air = np.asarray(list(requirements.values())) == AIR
    distance = np.count_nonzero((library[(slice(None), *positions)] == AIR) != need_air, axis=1)
    return np.argsort(distance, kind="stable")


def air_key(grid):
    return sha256(np.packbits(grid == AIR)).digest()


def evaluate_batch(drafts, wps, objects, pool, *, join_attempts=None):
    jobs = []
    for draft in drafts:
        if draft.grid is None:
            continue
        grid = draft.grid
        if grid.shape != (32, 32, 32) or grid.dtype != np.int8 or grid.min() < AIR or grid.max() > STAIR:
            raise ValueError("Expected a 32³ int8 draft with classes air, solid, and stair")
        jobs.append((grid, wps, objects, 32, CLEANUP, join_attempts))

    start = perf_counter()
    outcomes = list(map(share_pool.full, jobs)) if pool is None else pool.map(share_pool.full, jobs, chunksize=1)
    repair_seconds = perf_counter() - start
    results = iter(outcomes)
    records, grids = [], []
    for draft in drafts:
        if draft.grid is None:
            records.append(dict(status=draft.status, checker_ok=False))
            grids.append(None)
            continue
        final, placed, record, walk = next(results)
        ok = bool(record["checker_ok"] and record["playable_final"])
        records.append(dict(
            status="passed" if ok else "checker_failure",
            checker_ok=ok, raw_playable=bool(record["playable_before"]),
            raw_air=int(np.count_nonzero(draft.grid == AIR)),
            final_air=int(np.count_nonzero(final == AIR)),
            edits=int(np.count_nonzero(final != draft.grid)),
            repair_share=record["guarantee_share"],
            repair_ms=record["ms"], checker_message=record["checker_msg"],
            doors_dropped=record["doors_dropped"],
            retained_pairs=len(placed.doors), input_pairs=record["objects_in"]["keys"],
            cleanup_changed=record["cleanup_changed"], keys_moved=record["keys_moved"],
            witness_moves=len(walk) - 1 if walk else None,
        ))
        grids.append((draft.grid, final, placed, walk))
    return records, grids, repair_seconds


def select_attempt(records, budget):
    passing = (i for i, record in enumerate(records[:budget]) if record["checker_ok"])
    return min(passing, key=lambda i: records[i]["repair_share"], default=None)


def route_result(propose, wps, objects, attempts, copies, pool=None, *, join_attempts=None):
    """Measure the first attempt separately and reuse it in the larger budget."""
    records, grids, timing = [], [], {}
    generation = repair = 0.0
    for begin, end in ((0, 1), (1, attempts)):
        if begin >= end:
            continue
        start = perf_counter()
        drafts = propose(begin, end)
        generation += perf_counter() - start
        if len(drafts) != end - begin:
            raise ValueError("Each proposal slot must return a draft or an explicit failure")
        batch, levels, seconds = evaluate_batch(drafts, wps, objects, pool, join_attempts=join_attempts)
        records.extend(batch)
        grids.extend(levels)
        repair += seconds
        timing[end] = dict(draft_seconds=generation, repair_seconds=repair)

    selected, samples = {}, {}
    for n, seconds in timing.items():
        best = select_attempt(records, n)
        row = dict(
            **seconds, attempt=best, raw_playable_attempts=sum(r.get("raw_playable", False) for r in records[:n]),
            generated=sum("raw_playable" in r for r in records[:n]),
        )
        if best is not None:
            raw, final, placed, walk = grids[best]
            row.update(records[best], raw_copy=air_key(raw) in copies, final_copy=air_key(final) in copies)
            samples[f"raw_{n}"], samples[f"final_{n}"] = raw, final
            # Preserve all replay inputs, including deactivated cells inside hazard squares.
            samples[f"objects_{n}"] = objects_to_table(placed)
            samples[f"hazard_off_{n}"] = np.asarray(sorted(placed.hazard_off), dtype=np.int16).reshape(-1, 3)
            samples[f"walk_{n}"] = np.asarray(walk, dtype=np.int16).reshape(-1, 3)
        selected[str(n)] = row
    return dict(attempts=records, selected=selected), samples


def atomic_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


@contextmanager
def exclusive_run(path):
    """Prevent two invocations from writing the same run. Closing releases the lock."""
    with path.open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                if lock.tell() == 0:
                    lock.write(b"\x00")
                    lock.flush()
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Cannot acquire benchmark output lock {path}") from exc
        yield


def save_result(path, result, samples):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as out:
        np.savez_compressed(out, metadata=json.dumps(result, allow_nan=False), **samples)
    tmp.replace(path)


def load_result(path):
    with np.load(path, allow_pickle=False) as saved:
        return json.loads(saved["metadata"].item())


def summarize(rows, reference):
    summary = {}
    for n in BUDGETS:
        pairs = [(key, row["selected"][str(n)]) for key, row in rows.items() if str(n) in row["selected"]]
        if not pairs:
            continue
        all_rows = [row for _, row in pairs]
        passing = [row for row in all_rows if row["attempt"] is not None]
        deltas = []
        for key, row in pairs:
            match = reference.get(key, {}).get("selected", {}).get(str(n))
            if row["attempt"] is not None and match and match["attempt"] is not None:
                deltas.append(row["repair_share"] - match["repair_share"])
        stats = dict(
            routes=len(pairs), passed=len(passing), attempts=n * len(pairs),
            completion_rate=len(passing) / len(pairs),
            generated_rate=sum(row["generated"] for row in all_rows) / (n * len(pairs)),
            raw_playable_rate=sum(row["raw_playable_attempts"] for row in all_rows) / (n * len(pairs)),
            paired_with_tt=len(deltas),
            mean_repair_delta_vs_tt=float(np.mean(deltas)) if deltas else None,
            median_search_seconds=float(np.median([rows[key].get("search_seconds", 0) for key, _ in pairs])),
        )
        for status in ("contradiction", "work_limit", "checker_failure", "nonfinite_sample"):
            stats[status + "_count"] = sum(
                attempt["status"] == status for key, _ in pairs for attempt in rows[key]["attempts"][:n]
            )
        for field in ("repair_share", "edits", "raw_air", "final_air", "raw_copy", "final_copy", "doors_dropped"):
            stats[f"mean_{field}"] = float(np.mean([row[field] for row in passing])) if passing else None
        for field in ("draft_seconds", "repair_seconds"):
            stats[f"median_{field}"] = float(np.median([row[field] for row in all_rows]))
        stats["median_repair_share"] = float(np.median([row["repair_share"] for row in passing])) if passing else None
        summary[str(n)] = stats
    return summary


def average_groups(groups):
    """Average group-level metrics, giving each seed or held-out map equal weight."""
    output = {}
    for group in groups:
        for method, budgets in group.items():
            for budget, metrics in budgets.items():
                values = output.setdefault(method, {}).setdefault(budget, {})
                for key, value in metrics.items():
                    if value is not None:
                        values.setdefault(key, []).append(value)
    counts = {"routes", "passed", "attempts", "paired_with_tt"}
    return {
        method: {n: {
            key: sum(values) if key in counts or key.endswith("_count") else float(np.mean(values))
            for key, values in stats.items()
        } for n, stats in budgets.items()} for method, budgets in output.items()
    }
