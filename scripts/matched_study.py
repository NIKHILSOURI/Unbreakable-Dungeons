"""Single entry point for a CPU v2 matched-proposal study, resumable by method.

python scripts/matched_study.py run --workers 3
python scripts/matched_study.py verify
python scripts/matched_study.py reproduce --out results/my_new_run --workers 3
A partial run never receives a complete-study report.
"""
import argparse
from contextlib import nullcontext
from pathlib import Path
import platform
import shutil
from time import perf_counter

import numpy as np
import torch

from e_baselines import TTDrafts, ensure_manifest, seed_for, digest
from study_design import (ROOT, DEFAULT_OUT, METHODS, WFC, TRANSFORMERS, CONTROLS, check,
                          decode_route, load_design, seed_design, search_choices, stream)
from ugen import share_pool
from ugen.baselines.benchmark import (Draft, air_key, exclusive_run, route_mask, route_result,
                                      save_result, load_result)
from ugen.baselines.wfc import evaluate_single_job, pattern_counts
from ugen.baselines.world_gan import WorldGAN
from ugen.fullgraph import FullGraphSampler
from ugen.voxels import SOLID


def tt_batches(model, routes, group, batch, mismatch=False):
    """Same proposal noise across model variants; exactly one draw per item."""
    fmt = model.fmt
    sampler = FullGraphSampler(model.model, fmt, batch)
    start = fmt.det_start
    plans = routes[1:] + routes[:1] if mismatch else routes
    for begin in range(0, len(routes), batch):
        tic = perf_counter()
        prompt = plans[begin:begin + batch]
        prefixes = np.stack([fmt.build(w, obj, np.zeros(fmt.M, dtype=int))[:start]
                             for _, w, obj in prompt])
        seed = stream(group, begin, 2)
        tokens = sampler.sample_eager(prefix=torch.as_tensor(prefixes),
                                      generator=torch.Generator().manual_seed(seed), stop=start + 128)
        q = tokens[:, start:start + fmt.M] - fmt.OFF
        decoded = model.decode(q, 128)
        elapsed = (perf_counter() - tic) / batch
        for j, draft in enumerate(decoded):
            yield draft, elapsed, dict(prefix_route=prompt[j][0], batch_seed=seed, batch_row=j,
                                       tokens=q[j, :128].tolist())


def run_wfc(folder, pending, cfg, method, group, counts, copies, pool):
    jobs = []
    for ix, wps, objects in pending:
        mask = route_mask(wps, 32) if method == "wfc_route" else None
        task = (counts, cfg["wfc_weight"], stream(group, ix, 3), mask, cfg["wfc_max_checks"])
        jobs.append((ix, task, wps, objects, cfg["join_attempts"]))
    results = map(evaluate_single_job, jobs) if pool is None else pool.imap_unordered(
        evaluate_single_job, jobs, chunksize=1)
    for ix, result, samples in results:
        entry = result["selected"]["1"]
        if entry["attempt"] is not None:
            entry.update(raw_copy=air_key(samples["raw_1"]) in copies,
                         final_copy=air_key(samples["final_1"]) in copies)
        result["source"] = dict(draw_seed=stream(group, ix, 3))
        save_result(folder / f"{ix:04d}.npz", result, samples)


def run_condition(method, group, out, manifest, train, test, copies, patterns, pool):
    cfg = manifest["settings"]
    design = seed_design(manifest, train, group)
    parent = out / f"seed{group}"
    folder = parent / method
    folder.mkdir(parents=True, exist_ok=True)
    ensure_manifest(parent / "inputs.json", design)
    routes = list(map(decode_route, manifest["routes"]))
    pending = [r for r in routes if not (folder / f"{r[0]:04d}.npz").is_file()]
    if not pending:
        return
    tic = perf_counter()
    print(f"seed {group} · {method} · {len(pending)} remaining", flush=True)
    exemplar = train["G"][design["exemplar"]]
    if method in WFC:
        counts = pattern_counts(exemplar[None]).tobytes() if method == "wfc_one_example" else patterns
        run_wfc(folder, pending, cfg, method, group, counts, copies, pool)
    else:
        if method in TRANSFORMERS:
            checkpoint = cfg["tt_base" if method == "tt_base" else "tt_v2"][group]
            tt = TTDrafts("v2", train, ROOT / checkpoint, "cpu", ["tt"], print)
            batches = tt_batches(tt, routes, group, cfg["tt_batch"], method == "tt_mismatch")
        if method in ("random_tt128", "random_tt"):
            tt = TTDrafts("v2", train, None, "cpu", ["random_tt"], print)
        if method in ("random_raw", "retrieval_16", "retrieval"):
            library = train["G"][design["library_rows"]]
        if method == "world_gan":
            archive = ROOT / f"results/paired_cpu_20261209_gan/v2_seed{group}/world_gan/exemplar_0.pt"
            path = folder / "weights.pt"
            if not path.exists() and archive.exists():
                tmp = path.with_suffix(".copy")
                shutil.copyfile(archive, tmp)
                tmp.replace(path)
            # fit checks the training exemplar, settings, seed and source revision.
            gan = WorldGAN.fit(exemplar, path, seed_for(cfg["seed"], group, 0), "cpu", cfg["world_gan"])
            ensure_manifest(folder / "fit.json", dict(identity=gan.state["identity"], sha256=digest(path)))
        for ix, wps, obj in routes:
            target = folder / f"{ix:04d}.npz"
            if method in TRANSFORMERS:
                draft, seconds, provenance = next(batches)
            if target.is_file():
                continue
            if method not in TRANSFORMERS:
                start = perf_counter()
                if method in ("random_tt128", "random_tt"):
                    slot = int(np.random.default_rng(stream(group, ix, 4)).integers(tt.null_size))
                    keep = 128 if method == "random_tt128" else 512
                    codes = tt.null_codes([slot])
                    draft = tt.decode(codes, keep)[0]
                    provenance = dict(training_row=int(tt._null_rows[slot]), tokens=codes[0, :keep].tolist())
                elif method in ("random_raw", "retrieval_16", "retrieval"):
                    index = search_choices(library, group, ix, wps)[method]
                    provenance = dict(training_row=design["library_rows"][index])
                    draft = Draft(library[index])
                elif method == "real_pair":
                    draft, provenance = Draft(test["G"][ix]), dict(test_row=ix)
                elif method == "route_only":
                    draft, provenance = Draft(np.full((32, 32, 32), SOLID, np.int8)), {}
                elif method == "world_gan":
                    seed = stream(group, ix, 5)
                    g = gan.sample(seed)
                    draft = Draft(g, "nonfinite_sample" if g is None else "generated")
                    provenance = dict(draw_seed=seed)
                else:
                    raise ValueError(method)
                seconds = perf_counter() - start
            result, samples = route_result(lambda start, end: [draft], wps, obj, 1, copies,
                                           join_attempts=cfg["join_attempts"])
            result["selected"]["1"]["draft_seconds"] = seconds
            result["source"] = provenance
            save_result(target, result, samples)
    print(f"seed {group} · {method} finished in {perf_counter() - tic:.1f} s", flush=True)


def run(out, subset, workers):
    manifest, train, test, copies = load_design()
    out.mkdir(parents=True, exist_ok=True)
    with exclusive_run(out / "init.lock"):
        ensure_manifest(out / "design.json", manifest)
        ensure_manifest(out / "versions.json", dict(python=platform.python_version(), numpy=np.__version__,
                                                    torch=str(torch.__version__), device="cpu"))
        for group in range(3):
            parent = out / f"seed{group}"
            parent.mkdir(exist_ok=True)
            ensure_manifest(parent / "inputs.json", seed_design(manifest, train, group))
    print(f"{len(manifest['routes'])} distinct routes, three fixed seeds; {len(subset)} methods", flush=True)
    patterns = None
    if set(subset) & {"wfc", "wfc_route"}:
        patterns = pattern_counts(train["G"]).tobytes()
    context = share_pool.make_pool(workers) if set(subset) & set(WFC) and workers > 1 else nullcontext()
    with context as pool:
        for method in subset:
            with exclusive_run(out / f"{method}.lock"):
                for group in range(3):
                    run_condition(method, group, out, manifest, train, test, copies, patterns, pool)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify", "reproduce"))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=3, help="CPU processes for WFC draws")
    parser.add_argument("--family", choices=("all", "transformers", "controls", "wfc"), default="all")
    parser.add_argument("--replay-repair", action="store_true", help="Also repeat all saved repairs")
    args = parser.parse_args()
    if args.workers < 1 or (args.action != "run" and args.family != "all"):
        parser.error("Use positive workers and only subset explicit run stages")
    torch.set_num_threads(1)
    subset = {"all": METHODS, "transformers": TRANSFORMERS, "controls": CONTROLS, "wfc": WFC}[args.family]
    if args.action != "verify":
        run(args.out, subset, args.workers)
    if args.action != "run":
        from verify_study import verify
        verify(args.out, args.replay_repair, args.workers)


if __name__ == "__main__":
    main()

