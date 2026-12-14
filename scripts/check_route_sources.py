"""Optional provenance test after matched_study.py verify. Never retrains or repairs.

Replay 900 prompt draws and 300 reduced GAN samples from frozen weights. Check
every observed WFC neighbourhood on the raw proposal (not the repaired grid);
repeat every contradiction and one positive example per solver and seed. With
--all-wfc, regenerate the entire WFC cohort instead of this small draw check.
"""
import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np
import torch

from e_baselines import TTDrafts, digest, seed_for
from matched_study import tt_batches
from study_design import (DEFAULT_OUT, METHODS, ROOT, TRANSFORMERS, WFC, check, decode_route,
                          load_design, read, seed_design, stream)
from ugen.baselines.benchmark import route_mask
from ugen.baselines.evidence import logical_hash, valid_grid
from ugen.baselines.wfc import pattern_counts, sample_task
from ugen.baselines.world_gan import SOURCE_REVISION, WorldGAN
from verify_study import write_frozen


def validated_grid(path, row):
    with np.load(path, allow_pickle=False) as f:
        data = json.loads(f["metadata"].item())
        arrays = {k: f[k] for k in f.files if k != "metadata"}
    check(logical_hash(arrays, data["source"]) == row["trace_sha256"], f"Trace changed: {path}")
    check(data["attempts"][0]["status"] == row["status"], f"Status changed: {path}")
    g = arrays.get("raw_1")
    if row["status"] == "passed":
        check(g is not None and valid_grid(g), f"Missing raw grid: {path}")
    else:
        check(not arrays, f"Failed draw carried a grid: {path}")
    return g, data["source"]


def observed_only(grid, counts):
    return not np.any((pattern_counts(grid[None]) > 0) & (counts == 0))


def verify_sources(out, all_wfc=False):
    torch.set_num_threads(1)
    manifest, train, _, _ = load_design()
    cfg = manifest["settings"]
    report = out / "report"
    summary = read(report / "summary.json")
    check(manifest == read(out / "design.json") and digest(out / "design.json") == summary["design_sha256"]
          and digest(report / "rows.csv") == summary["rows_sha256"], "Run the full verifier first")
    routes = list(map(decode_route, manifest["routes"]))
    rows = list(csv.DictReader(io.StringIO((report / "rows.csv").read_text())))
    index = {(r["method"], int(r["seed"]), int(r["route"])): r for r in rows}
    required = {(m, s, r[0]) for m in METHODS for s in range(3) for r in routes}
    check(set(index) == required and len(rows) == len(required), "Missing or duplicated cell")
    total = dict(transformer_draws=0, gan_draws=0, wfc_patterns_checked=0, wfc_draws=0, wfc_failures=0)
    patterns = pattern_counts(train["G"])
    for seed in range(3):
        d = out / f"seed{seed}"
        design = seed_design(manifest, train, seed)
        check(read(d / "inputs.json") == design, "Unexpected exemplar or library")
        for name in TRANSFORMERS:
            weights = ROOT / cfg["tt_base" if name == "tt_base" else "tt_v2"][seed]
            model = TTDrafts("v2", train, weights, "cpu", ["tt"], print)
            batches = tt_batches(model, routes, seed, cfg["tt_batch"], name == "tt_mismatch")
            for (ix, _, _), (draft, _, source) in zip(routes, batches, strict=True):
                path = d / name / f"{ix:04d}.npz"
                g, saved = validated_grid(path, index[name, seed, ix])
                check(source == saved and np.array_equal(draft.grid, g), f"Prompt replay mismatch: {path}")
                total["transformer_draws"] += 1
            print(f"seed {seed}: matched every {name} token and raw grid", flush=True)
            del model
        folder = d / "world_gan"
        info = read(folder / "fit.json")
        check(info["sha256"] == digest(folder / "weights.pt"), "Unexpected GAN weights")
        state = torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
        expected = dict(grid=design["exemplar_sha256"], shape=[32]*3, seed=seed_for(cfg["seed"], seed, 0),
                        settings=cfg["world_gan"], revision=SOURCE_REVISION)
        check(info["identity"] == state["identity"] == expected and len(state["generators"]) == 4,
              "Wrong GAN exemplar or fit")
        gen = WorldGAN(state, "cpu")
        for ix, _, _ in routes:
            path = folder / f"{ix:04d}.npz"
            g, saved = validated_grid(path, index["world_gan", seed, ix])
            noise = stream(seed, ix, 5)
            check(saved == dict(draw_seed=noise) and np.array_equal(g, gen.sample(noise)),
                  f"GAN replay mismatch: {path}")
            total["gan_draws"] += 1
        print(f"seed {seed}: matched every reduced GAN sample", flush=True)
        for name in WFC:
            counts = pattern_counts(train["G"][[design["exemplar"]]]) if name == "wfc_one_example" else patterns
            positive_rerun = False
            for ix, wps, _ in routes:
                path = d / name / f"{ix:04d}.npz"
                row = index[name, seed, ix]
                g, saved = validated_grid(path, row)
                noise = stream(seed, ix, 3)
                check(saved == dict(draw_seed=noise), f"Wrong WFC draw: {path}")
                if g is not None:
                    check(observed_only(g, counts), f"Unobserved WFC neighbourhood: {path}")
                    total["wfc_patterns_checked"] += 1
                    if positive_rerun and not all_wfc:
                        continue
                    positive_rerun = True
                req = route_mask(wps, 32) if name == "wfc_route" else None
                raw, status = sample_task((counts.tobytes(), cfg["wfc_weight"], noise, req, cfg["wfc_max_checks"]))
                if g is None:
                    check(raw is None and status == row["status"], f"WFC failure did not repeat: {path}")
                    total["wfc_failures"] += 1
                else:
                    check(status == "generated" and np.array_equal(raw, g), f"WFC draw mismatch: {path}")
                    total["wfc_draws"] += 1
        print(f"seed {seed}: WFC neighbourhoods and requested replays matched", flush=True)
    result = dict(rows_sha256=summary["rows_sha256"], all_wfc=all_wfc, **total)
    name = "source-replay-all.json" if all_wfc else "source-replay.json"
    write_frozen(report/name, (json.dumps(result, indent=2) + "\n").encode())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--all-wfc", action="store_true")
    a = parser.parse_args()
    verify_sources(a.out, a.all_wfc)
