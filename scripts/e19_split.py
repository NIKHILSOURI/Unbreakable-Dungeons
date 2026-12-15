"""Split each method's repair share into edits on the requested route cells and edits elsewhere.

Secondary analysis added on 14 Dec 2026 after seeing the CPU pilot (results/route_study_v1), before the GPU run.
Both parts are per 100 open cells of the final grid and add up to repair_per_100.
Run: python e19_split.py ../results/e19_v2/rows.csv   (any number of rows.csv files)
"""
import csv
import sys
from collections import defaultdict
from statistics import mean, median

rows = [r for f in sys.argv[1:] for r in csv.DictReader(open(f, newline=""))]
by = defaultdict(list)
for r in rows:
    if r["passed"] == "1":
        by[r["method"]].append(r)

print("| Method | Levels | Total (median) | On route | Away from route (median) | Raw copies |")
print("|---|---|---|---|---|---|")
for m, rs in sorted(by.items(), key=lambda kv: mean(float(r["repair_per_100"]) for r in kv[1])):
    tot = [float(r["repair_per_100"]) for r in rs]
    off = [100 * int(r["off_route_edits"]) / max(int(r["final_air"]), 1) for r in rs]
    on = [t - o for t, o in zip(tot, off)]
    assert all(o >= -1e-9 for o in on), m  # off-route edits can never exceed all edits
    copies = sum(r["raw_copy"] == "1" for r in rs)
    print(f"| {m} | {len(rs)} | {mean(tot):.2f} ({median(tot):.2f}) | {mean(on):.2f} | "
          f"{mean(off):.2f} ({median(off):.2f}) | {copies}/{len(rs)} |")
