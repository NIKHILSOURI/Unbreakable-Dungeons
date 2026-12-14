"""Route-study evidence index and a single command to resume, verify and report.

Run from the repository root. --all reuses the fixed raw draws already saved in
the study, or resumes missing work. For an untouched new repetition instead,
use matched_study.py reproduce --out NEW_PATH --replay-repair.
"""
import argparse
import csv
import json
from pathlib import Path
from collections import Counter

from e_baselines import digest
from study_design import DEFAULT_OUT, METHODS, check, read
from study_history import archive
from verify_study import paired, summarize, write_frozen

REPORT = DEFAULT_OUT/"report"
NAMES = {
    "tt": "TT, self-trained", "tt_base": "TT, before self-training",
    "tt_mismatch": "TT, shifted plan", "random_tt128": "Random TT, 128",
    "random_tt": "Random TT, 512", "random_raw": "Unranked training layout",
    "retrieval_16": "Search 16 layouts", "retrieval": "Search 1,000 layouts",
    "wfc": "WFC, unrestricted", "wfc_route": "WFC, pinned route",
    "wfc_one_example": "WFC, single example", "world_gan": "World-GAN, reduced",
    "route_only": "Solid rock", "real_pair": "Source level",
}


def gates(rows):
    """All three draws for every gated route, or no interval for the method."""
    cols = ("lock_gates_preserved", "final_gates_preserved")
    targets = {r["route"] for r in rows if r["input_pairs"]}
    check(targets, "Missing gated routes")
    out = {}
    for method in METHODS:
        cases = [r for r in rows if r["method"] == method and r["input_pairs"]]
        keys = {(r["route"], r["seed"]) for r in cases}
        expected = {(route, s) for route in targets for s in range(3)}
        check(keys == expected and len(keys) == len(cases), f"Unpaired gate targets for {method}")
        if any(not r["passed"] for r in cases):
            out[method] = {"status": "missing gated outputs; no complete-cohort estimate"}
            continue
        branches = []
        for r in cases:
            for branch, field in zip(("carve", "full"), cols):
                check(r[field] in (0, 1), "Missing gate outcome")
                branches.append(dict(method=branch, passed=1, seed=r["seed"],
                                     route=r["route"], points=100 * r[field]))
        direct = paired(branches, "full", "carve", "points")
        if method == "tt_mismatch":
            direct.pop("interval95")
        before = Counter({route: 0 for route in targets})
        after = before.copy()
        for r in cases:
            before[r["route"]] += r[cols[0]]
            after[r["route"]] += r[cols[1]]
        out[method] = dict(full_minus_carve_percentage_points=direct,
                           carved_histogram=[list(before.values()).count(k) for k in range(4)],
                           full_histogram=[list(after.values()).count(k) for k in range(4)],
                           gained=sum(r[cols[0]] < r[cols[1]] for r in cases),
                           lost=sum(r[cols[0]] > r[cols[1]] for r in cases))
    return len(targets), out


def render():
    data = read(REPORT / "summary.json")
    design = DEFAULT_OUT / "design.json"
    check(data["rows_sha256"] == digest(REPORT / "rows.csv") and
          data["design_sha256"] == digest(design), "Stale design or rows")
    with (REPORT / "rows.csv").open(newline="") as f:
        rows = [{k: v if k in ("method", "status", "trace_sha256") else json.loads(v) if v else None
                 for k, v in row.items()} for row in csv.DictReader(f)]
    calculated = summarize(rows, [r["index"] for r in read(design)["routes"]])
    check(all(data[k] == value for k, value in calculated.items()), "Summary disagrees with replay rows")
    check(data["proposals"] == 4200 and len(data["conditions"]) == 14, "Incomplete study")
    check(set(data["conditions"]) == set(METHODS) == set(NAMES), "Method list changed")
    proof = read(REPORT / "repair-replay.json")
    check(proof == dict(rows_sha256=data["rows_sha256"], exact_repairs=data["verified_walks"]),
          "Missing or stale full repair replay")
    n, branches = gates(rows)
    payload = dict(rows_sha256=data["rows_sha256"], gated_routes=n, by_method=branches)
    write_frozen(REPORT / "branch-effects.json", (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode())
    lines = [
        "# What did the generator do, and what did repair add?", "",
        "100 new held-out procedural plans × three seed groups × 14 conditions. Every method submitted at most "
        "one draft per slot. The two references repeat by design. A missing grid counts against completion. "
        "All 4,170 completed levels matched their deterministic repair rerun and passed a separate walk replay. "
        "Single-example WFC failed to construct a grid in 30 slots.", "",
        "## Exit and progression are separate tests", "",
        "A valid walk is enough for the first three columns. The next two require every requested pair to remain "
        "and every door to be necessary: shut any one of them and the exit must become unreachable. "
        "Carve and full repair start from the same raw grid. Carve changes no objects.", "",
        "| Proposal | Raw / 300 | Carve / 300 | Full / 300 | All doors: carve | All doors: full | Mean edits | Mean air | Edits per 100 air |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in NAMES.items():
        r = data["conditions"][key]
        d = r["gated_outputs"]
        lines.append(f"| {label} | {r['raw_reachable']} | {r['lock_reachable']} | {r['passed']} | "
                     f"{r['lock_gates_preserved']}/{d} | {r['final_gates_preserved']}/{d} | "
                     f"{r['edited_voxels']['mean']:,.2f} | {r['final_air']['mean']:,.1f} | "
                     f"{r['repair_per_100']['mean']:.2f} |")
    lines.extend([
        "", "Door counts condition on completed gated trials. Cost columns condition on completed levels. "
        "Count the voxels that differ from raw, not object moves or writes. The last column is the mean of "
        "each grid’s edits divided by its final air count × 100, not the ratio of column means. "
        "It can exceed 100. Solid rock leaves almost no space, which is why a low edit count is not enough.",
        "", "## How often did full repair make a difference for the same route?", "",
        f"The {n} gated routes each have three trials. The first two columns count routes where all three draws "
        "preserved every door. The next two count individual trials that gained or lost this property. "
        "The last column is the difference in success rate, full minus carve, in percentage points. "
        "Intervals are descriptive 95% route bootstraps, not independent-seed or multiple-testing claims.", "",
        "| Proposal | Carve, 3/3 | Full, 3/3 | Gained | Lost | Difference [interval] |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for key, label in NAMES.items():
        r = branches[key]
        if "status" in r:
            lines.append(f"| {label} | – | – | – | – | Missing outcomes |")
            continue
        e = r["full_minus_carve_percentage_points"]
        # An input for the shifted condition is another target in the same cycle.
        low, high = e.get("interval95", (None, None))
        interval = f"[{low:.1f}, {high:.1f}]" if key != "tt_mismatch" else "(cyclic prompts)"
        lines.append(f"| {label} | {r['carved_histogram'][3]}/{n} | {r['full_histogram'][3]}/{n} | "
                     f"{r['gained']} | {r['lost']} | {e['mean']:+.1f} {interval} |")
    lines.extend(["", "## Paired comparison of edit cost", "",
                  "Subtract the second method from the first on the same route and seed, average the three "
                  "differences for a route, then bootstrap the 100 route means 10,000 times. Negative values "
                  "mean fewer edits for the first method. The shifted prompt uses the next target in the "
                  "permutation, so only its descriptive difference is shown.", "",
                  "| First | Second | Mean difference in cells | 95% interval | Fewer / equal / more routes |",
                  "|---|---|---:|---:|---:|"])
    for name, metrics in data["contrasts"].items():
        a, b = name.split("-minus-")
        e = metrics["edited_voxels"]
        ci = " to ".join(f"{x:+.1f}" for x in e.get("interval95", [])) or "–"
        lines.append(f"| {NAMES[a]} | {NAMES[b]} | {e['mean']:+.1f} | {ci} | "
                     f"{e['lower']} / {e['ties']} / {e['higher']} |")
    lines.extend([
        "", "The nested searches rank 16 or 1,000 training grids but repair only one. Those grids are reusable "
        "training examples, not novel model outputs. The shifted control changes both plan and objects, not "
        "the repair target. The GAN used three existing reduced fits, not the full training schedule. "
        "These workloads are neither time- nor storage-matched.", "",
        "[Full rows](rows.csv) · [paired estimates](summary.json) · [branch effects](branch-effects.json) · "
        "[repair replay](repair-replay.json) · [historical aggregates](archives.json) · "
        "[study design](../design.json) · [reproduction command](../../../scripts/matched_study.py)", "",
    ])
    (REPORT / "comparison.md").write_text("\n".join(lines))
    print("Rebuilt comparison.md from the complete, verified cohort.")


def may_resume(out):
    """A frozen CSV implies committed evidence, not permission to regenerate missing cells.

    Git normally omits raw NPZs and local GAN checkpoints. Recreating them in
    a table-only checkout would mix new timings into an older immutable run.
    """
    report = out / "report"
    if not any((report / p).exists() for p in ("rows.csv", "summary.json", "repair-replay.json")):
        return True
    advice = ("This folder has frozen results, but is missing saved evidence. Restore the complete "
              "local run or use matched_study.py reproduce --out NEW_PATH --replay-repair and "
              "route_report.py --compare NEW_PATH. Do not overwrite the existing trial records.")
    check((out / "design.json").is_file(), advice)
    design = json.loads((out / "design.json").read_text())
    ids = [r["index"] for r in design["routes"]]
    needed = {f"{ix:04d}.npz" for ix in ids}
    for seed in range(3):
        folder = out / f"seed{seed}"
        for name in ("inputs.json", "world_gan/fit.json", "world_gan/weights.pt"):
            check((folder / name).is_file(), f"{advice} Missing seed {seed}: {name}")
        for method in METHODS:
            actual = {p.name for p in (folder / method).glob("*.npz") if p.is_file()}
            check(actual == needed, f"{advice} Check seed {seed}, method {method}.")
    return False


def compare(reference, replica):
    """Compare every logical record, skipping the two elapsed-time fields only."""
    def records(out):
        report = out / "report"
        summary = json.loads((report / "summary.json").read_text())
        proof = json.loads((report / "repair-replay.json").read_text())
        design = out / "design.json"
        table = report / "rows.csv"
        check(digest(design) == summary["design_sha256"] and digest(table) == summary["rows_sha256"]
              and proof == dict(rows_sha256=summary["rows_sha256"], exact_repairs=summary["verified_walks"]),
              f"Stale output or incomplete repair replay: {out}")
        with table.open(newline="") as f:
            rows = list(csv.DictReader(f))
        keyed = {(r["method"], int(r["seed"]), int(r["route"])):
                 {k: v for k, v in r.items() if k not in ("draft_seconds", "repair_seconds")} for r in rows}
        ids = [r["index"] for r in json.loads(design.read_text())["routes"]]
        expected = {(m, seed, ix) for m in METHODS for seed in range(3) for ix in ids}
        check(len(rows) == len(keyed) == summary["proposals"] and set(keyed) == expected,
              f"Unpaired replica: {out}")
        return summary["design_sha256"], keyed
    base, expected = records(reference)
    new, observed = records(replica)
    check(base == new, "Design mismatch")
    for key in expected:
        check(expected[key] == observed[key], f"Scientific result changed for {key}")
    print(f"{len(expected)} logical rows including trace hashes matched. Elapsed times were not compared.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare", type=Path, help="Compare a separately verified repeat with the frozen run")
    mode.add_argument("--all", action="store_true", help="Resume draws, repeat repairs and branch tests, "
                        "resample learned sources and regenerate reports")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Positive worker count required")
    if args.compare is not None:
        return compare(DEFAULT_OUT, args.compare)
    if args.all:
        import torch
        from matched_study import run
        from verify_study import verify
        from check_route_sources import verify_sources
        torch.set_num_threads(1)
        if may_resume(DEFAULT_OUT):
            run(DEFAULT_OUT, METHODS, args.workers)
        verify(DEFAULT_OUT, full=True, workers=args.workers)
        verify_sources(DEFAULT_OUT)
    old = archive()
    write_frozen(REPORT / "archives.json", (json.dumps(old, indent=2, allow_nan=False) + "\n").encode())
    render()


if __name__ == "__main__":
    main()
