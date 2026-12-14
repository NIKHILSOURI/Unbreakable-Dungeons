"""Recompute context numbers from archived JSON without rerunning the GPU or redistributing maps."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def require(v, message):
    if not v:
        raise ValueError(message)


def archive():
    sources = {}

    def load(relative):
        p = RESULTS / relative
        raw = p.read_bytes()
        sources[relative] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    def latest_complete(name, key):
        options = sorted((RESULTS / name).glob("*/metrics.json"))
        valid = [p for p in options if key in json.loads(p.read_bytes())]
        require(valid, f"No completed archive: {name}")
        return load(valid[-1].relative_to(RESULTS).as_posix())[key]

    ladder = load("e5_ladder/20261123-204424/metrics.json")["results"]
    e5 = {}
    for name, by_seed in ladder.items():
        require(set(by_seed) == {"0", "1", "2"}, f"Unmatched historical seeds: {name}")
        e5[name] = {}
        for n in ("1",) if name == "B2_real_pair" else ("1", "16"):
            arr = np.asarray([by_seed[str(s)][n] for s in range(3)])
            require(arr.shape == (3, 100) and np.isfinite(arr).all(), "Wrong historical cohort size")
            e5[name][n] = float(arr.mean() * 100)

    def paired_archive(groups):
        rows = [latest_complete(group, f"seed{seed}_connect_k128")["per_route"] for group, seed in groups]
        out = {}
        for n in ((1, 4, 16, 64) if groups[0][0].startswith('e6_') else (1, 16)):
            a, b = [np.asarray([r[f"{kind}_N{n}"] for r in rows]) * 100 for kind in ("model", "null")]
            require(a.shape == b.shape == (len(groups), 100) and np.isfinite(a + b).all(), "Missing archive")
            out[str(n)] = dict(cases=int(a.size), mean=[float(a.mean()), float(b.mean())],
                               median=[float(np.median(a)), float(np.median(b))],
                               wins_ties_losses=[int(np.sum(a < b)), int(np.sum(a == b)), int(np.sum(a > b))])
        return out

    human = {k: paired_archive([(f"e17_{k}_f{f}", 0) for f in range(6)]) for k in ("tt", "pca")}
    proc = {k: paired_archive([(f"e16_{k}_s{s}", s) for s in range(3)]) for k in ("caves", "towers")}
    sweep = paired_archive([(f"e6_bestofn_after_s{s}", s) for s in range(3)])
    e7 = load("e7_fuzz/20261123-220344/metrics.json")
    require(e7["n"] == sum(k["n"] for k in e7["by_kind"].values()) == 100000
            and e7["failures"] == sum(k["fail"] for k in e7["by_kind"].values()) == 0, "Stress count")
    audits = [latest_complete(f"e8_objects_s{s}", f"seed{s}_connect_k128")["cascade"]["model_N16"]["e8"]
              for s in range(3)]
    totals = {k: int(sum(row[k] for row in audits)) for k in ("levels", "doors_nec_after", "n_doors",
              "doors_dropped", "n_chests", "chests_reachable")}
    basis = load("e2_rd/20261123-204017/metrics.json")["rows"]
    overlap = {}
    for model, rank in (("TT", 512), ("PCA", 0)):
        vals = [r["iou"] for r in basis if r["kind"] == model and r["R"] == rank and r["cols"] == 128]
        require(len(vals) == 3, "Missing basis fit")
        overlap[model] = float(np.mean(vals))
    speed = load("e15_timing/20261129-044125/metrics.json")
    latency = {}
    for model in ("TT", "PCA"):
        latency[model] = {"basis_MiB": speed[model + "_basis"]["numbers"] * 4 / 2**20}
        for n in (1, 16):
            measured = speed["rows"][f"{model}_gpu_N{n}"]["total"]
            require(measured["n"] == 1500, "Wrong timing denominator")
            latency[model][str(n)] = [measured["median_ms"], measured["p95_ms"]]
    demo = load("e18_demo/20261129-163100/report.json")
    streaming = {k: demo[k] for k in ("walk_minutes", "chunks_walked", "stalls")}
    streaming.update({k: demo["server"][k] for k in ("chunks", "checker_ok", "store_bytes_median",
                                                    "voxel_store_bytes_median")})
    return dict(sources_sha256=sources, e5=e5, e6=sweep, e7=dict(n=e7["n"], failures=e7["failures"]),
                e8=totals, e2=overlap, e15=latency, e16=proc, e17=human, e18=streaming)


if __name__ == "__main__":
    print(json.dumps(archive(), indent=2, allow_nan=False))
