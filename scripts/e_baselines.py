"""Paired baseline comparison. See docs/STATUS.md for local and CUDA commands."""

import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import torch
import yaml

from common import ROOT, git_hash
from ugen import share_pool
from ugen.baselines.benchmark import (
    Draft, air_key, atomic_json, average_groups, exclusive_run, load_result, rank_library, route_mask,
    route_result, save_result, summarize,
)
from ugen.baselines.wfc import evaluate_single_job, pattern_counts, sample_task
from ugen.baselines.world_gan import SOURCE_REVISION, WorldGAN
from ugen.dreamcubed import MAPS
from ugen.fullgraph import FullGraphSampler
from ugen.model import LevelTransformer, SIZES
from ugen.qtt import TTBasis
from ugen.tokens import Quantizer
from ugen.tokens_v2 import SeqV2
from ugen.voxels import AIR, SOLID
from e5_ladder import route_wps


ROOT = Path(ROOT)
DATA = ROOT / "data"
METHODS = (
    "tt", "random_tt", "random_raw", "retrieval", "route_only", "real_pair",
    "wfc", "wfc_route", "wfc_one_example", "world_gan",
)
WFC_METHODS = {"wfc", "wfc_route", "wfc_one_example"}
REFERENCE = {"route_only", "real_pair"}
TT_METHODS = {"tt", "random_tt"}


def read_data(path, keys):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. See the baseline commands in docs/STATUS.md.")
    with np.load(path, allow_pickle="WALK" in keys) as data:
        return {key: data[key] for key in keys}


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def seed_for(*parts):
    return int(np.random.SeedSequence(parts).generate_state(1)[0])


def eligible_rows(data):
    rows = []
    for index, (walk, objects) in enumerate(zip(data["WALK"], data["OBJ"])):
        wps = route_wps([tuple(p) for p in walk], objects)
        if 2 <= len(wps) <= 32:
            rows.append((index, wps, objects))
    return rows


def choose_routes(data, n, seed):
    rows = eligible_rows(data)
    if len(rows) < n:
        raise ValueError(f"Requested {n} eligible routes but only {len(rows)} are available")
    indices = np.random.default_rng(seed).choice(len(rows), n, replace=False)
    return [rows[i] for i in indices]


def fold_groups(dataset, config, smoke):
    if dataset == "v2":
        checkpoints = config["tt_v2"][:1] if smoke else config["tt_v2"]
        return [("v2", i, ROOT / path) for i, path in enumerate(checkpoints)]
    groups = []
    for fold in range(len(MAPS)):
        name = f"dreamcubed_f{fold}"
        matches = sorted((ROOT / "results" / f"e17_tt_f{fold}").glob("*/model_seed0_selftrain.pt"))
        groups.append((name, fold, matches[-1] if matches else None))
    return groups


class TTDrafts:
    def __init__(self, dataset, train, checkpoint, device, methods, log):
        self.device = device
        self.fmt = SeqV2(NW=32, M=512)
        self.basis = TTBasis.load(DATA / f"basis_{dataset}_R512_M512.pt", device=device)
        eligible = np.array([index for index, _, _ in eligible_rows(train)], dtype=np.intp)
        if dataset == "v2":
            state = read_data(DATA / "quantizer_v2_M512.npz", ("M", "NL", "lo", "hi"))
            state["M"], state["NL"] = int(state["M"]), int(state["NL"])
            self.quantizer = Quantizer.from_state(state)
            if "random_tt" in methods:
                # A small held-out evaluation rarely draws every code in the null library.
                # Keep the exact same indices and quantizer but encode only on first use.
                self._null_grids, self._null_rows = train["G"], eligible[:2000]
                self._null_cache = {}
                self.null_size = len(self._null_rows)
        else:
            log(f"Rebuilding {dataset} training quantizer from its fold")
            codes = self.basis.encode(train["G"][eligible])
            self.quantizer = Quantizer(codes, self.fmt.M)
        if "random_tt" in methods and dataset != "v2":
            self.null = self.quantizer.q(codes[:2000])
            self.null_size = len(self.null)
        self.samplers = {}
        if "tt" in methods:
            self.model = LevelTransformer(self.fmt.V, self.fmt.L, **SIZES["M"]).to(device)
            self.model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
            self.model.eval()

    def decode(self, quantized, keep):
        codes = self.quantizer.dq_t(torch.as_tensor(quantized, device=self.device))
        return [Draft(grid) for grid in self.basis.decode_t(codes, keep).cpu().numpy()]

    def null_codes(self, ids):
        if not hasattr(self, "_null_cache"):
            return self.null[ids]
        missing = sorted(set(ids) - self._null_cache.keys())
        if missing:
            raw = self._null_grids[self._null_rows[missing]]
            codes = self.quantizer.q(self.basis.encode(raw))
            self._null_cache.update(zip(missing, codes))
        return np.stack([self._null_cache[i] for i in ids])

    def sample(self, wps, objects, count, seed):
        if count not in self.samplers:
            self.samplers[count] = FullGraphSampler(self.model, self.fmt, count)
        sampler = self.samplers[count]
        sample = sampler.sample if self.device == "cuda" else sampler.sample_eager
        start = self.fmt.det_start
        prefix = self.fmt.build(wps, objects, np.zeros(self.fmt.M, dtype=int))[:start]
        prefix = torch.as_tensor(prefix, device=self.device).expand(count, -1)
        generator = torch.Generator(device=self.device).manual_seed(seed)
        tokens = sample(prefix=prefix, generator=generator, stop=start + 128)
        return self.decode(tokens[:, start:start + self.fmt.M] - self.fmt.OFF, 128)


def tune_wfc(config, path, pool):
    seed = config["seed"]
    train_path = DATA / "v2_train.npz"
    validation_path = DATA / "v2_val.npz"
    train = read_data(train_path, ("G",))["G"]
    validation = read_data(validation_path, ("WALK", "OBJ"))
    routes = choose_routes(validation, config["wfc"]["tune_routes"], seed)
    counts = pattern_counts(train).tobytes()
    target = float(np.median(np.count_nonzero(train == AIR, axis=(1, 2, 3))))
    limits = config["wfc"]["max_checks"]
    scores = []
    for weight in (1.0, 0.25, 0.0625):
        jobs = [
            (counts, weight, seed_for(seed, index, constrained), route_mask(wps, 32) if constrained else None, limits)
            for index, wps, _ in routes for constrained in (0, 1)
        ]
        outcomes = map(sample_task, jobs) if pool is None else pool.map(sample_task, jobs, chunksize=1)
        air = [int(np.count_nonzero(grid == AIR)) for grid, _ in outcomes if grid is not None]
        gap = abs(float(np.median(air)) - target) if air else None
        scores.append(dict(weight=weight, completed=len(air), attempts=len(jobs), air_gap=gap))
        print(scores[-1], flush=True)
    chosen = max(scores, key=lambda x: (x["completed"], -(x["air_gap"] or 0), x["weight"]))
    atomic_json(path, dict(
        weight=chosen["weight"], scores=scores, seed=seed, max_checks=limits,
        train_sha256=digest(train_path), validation_sha256=digest(validation_path),
        validation_routes=[i for i, _, _ in routes],
    ))


def exemplar_sources(dataset, group, train, seed):
    if dataset == "v2":
        permutation = np.random.default_rng(seed_for(seed, 4)).permutation(len(train))
        i = int(permutation[group])
        return [(f"v2_train:{i}", train[i])]
    samples = []
    for map_index, name in enumerate(MAPS):
        if map_index == group:
            continue
        data = read_data(DATA / f"dreamcubed_{name}.npz", ("G", "SRC"))
        rng = np.random.default_rng(seed_for(seed, group, map_index))
        i = int(rng.integers(len(data["G"])))
        samples.append((f"{name}:{data['SRC'][i]}", data["G"][i].copy()))
    return samples


def make_proposer(method, context, index, wps, objects, exemplar, world, pool):
    config = context["config"]
    base = seed_for(config["seed"], context["group"], index, METHODS.index(method))
    requirements = route_mask(wps, 32) if method in {"retrieval", "wfc_route"} else None
    library_order = None
    tt = context.get("tt")

    def propose(begin, end):
        nonlocal library_order
        seeds = [seed_for(base, slot) for slot in range(begin, end)]
        if method == "tt":
            return tt.sample(wps, objects, end - begin, seeds[0])
        if method == "random_tt":
            ids = [np.random.default_rng(seed).integers(tt.null_size) for seed in seeds]
            return tt.decode(tt.null_codes(ids), 512)
        if method in {"retrieval", "random_raw"}:
            library = context["library"]
            if library_order is None:
                start = perf_counter()
                library_order = (
                    rank_library(library, requirements) if method == "retrieval"
                    else np.random.default_rng(base).permutation(len(library))
                )
                context["search_seconds"] = perf_counter() - start
            return [Draft(library[i]) for i in library_order[begin:end]]
        if method == "real_pair":
            return [Draft(context["test"][index])]
        if method == "route_only":
            return [Draft(np.full((32, 32, 32), SOLID, dtype=np.int8))]
        if method == "world_gan":
            drafts = [world[exemplar].sample(seed) for seed in seeds]
            return [Draft(grid, "nonfinite_sample" if grid is None else "generated") for grid in drafts]
        counts = context["single_patterns"][exemplar] if method == "wfc_one_example" else context["patterns"]
        jobs = [(counts, context["weight"], seed, requirements, config["wfc"]["max_checks"]) for seed in seeds]
        outcomes = map(sample_task, jobs) if pool is None else pool.map(sample_task, jobs, chunksize=1)
        return [Draft(grid, status) for grid, status in outcomes]

    return propose


def evaluate_group(dataset, group, checkpoint, config, args, weight, pool):
    methods = args.methods
    group_path = args.out / (f"v2_seed{group}" if dataset == "v2" else dataset)
    group_path.mkdir(exist_ok=True)
    split = "val" if args.smoke else "test"
    train_path, test_path = DATA / f"{dataset}_train.npz", DATA / f"{dataset}_{split}.npz"
    train_keys = ("G", "WALK", "OBJ") if set(methods) & TT_METHODS else ("G",)
    train = read_data(train_path, train_keys)
    test = read_data(test_path, ("G", "WALK", "OBJ"))
    routes = choose_routes(test, config["routes"], seed_for(config["seed"], 5))

    manifest = dict(dataset=dataset, group=group, train=digest(train_path), test=digest(test_path))
    if set(methods) & TT_METHODS:
        basis_path = DATA / f"basis_{dataset}_R512_M512.pt"
        if not basis_path.is_file() or ("tt" in methods and checkpoint is None):
            raise FileNotFoundError(f"Missing {dataset} TT assets. Reproduce the fold with scripts/e3_v2.py.")
        manifest["tt_basis"] = digest(basis_path)
        if dataset == "v2":
            manifest["tt_quantizer"] = digest(DATA / "quantizer_v2_M512.npz")
        if "tt" in methods:
            manifest["tt_checkpoint"] = str(checkpoint.relative_to(ROOT))
            manifest["tt_checkpoint_sha256"] = digest(checkpoint)

    used_exemplars = set(methods) & {"world_gan", "wfc_one_example"}
    exemplars = exemplar_sources(dataset, group, train["G"], config["seed"]) if used_exemplars else []
    order = np.arange(len(routes), dtype=int) % max(1, len(exemplars))
    np.random.default_rng(seed_for(config["seed"], group, 6)).shuffle(order)
    manifest["exemplars"] = [
        dict(id=name, sha256=hashlib.sha256(grid.tobytes()).hexdigest()) for name, grid in exemplars
    ]
    library = np.random.default_rng(seed_for(config["seed"], group, 7)).choice(
        len(train["G"]), min(config["library"], len(train["G"])), replace=False
    )
    if set(methods) & {"random_raw", "retrieval"} and len(library) < config["attempts"]:
        raise ValueError("Retrieval needs at least one library grid per candidate slot")
    manifest["library_rows"] = library.tolist()
    manifest["routes"] = [
        dict(index=i, waypoints=wps, objects=objects.tolist(), exemplar=int(e) if exemplars else None)
        for (i, wps, objects), e in zip(routes, order)
    ]
    ensure_manifest(group_path / "inputs.json", manifest)

    def log(message):
        print(f"[{group_path.name}] {message}", flush=True)

    context = dict(
        config=config, group=group, test=test["G"], library=train["G"][library], weight=weight,
    )
    copy_keys, world, setup = None, {}, {}
    rows = {}
    for method_index, method in enumerate(methods):
        rows[method] = {}
        method_path = group_path / method
        method_path.mkdir(exist_ok=True)
        paths = [method_path / f"{index:04d}.npz" for index, _, _ in routes]
        if not all(path.is_file() for path in paths):
            if copy_keys is None:
                copy_keys = {air_key(grid) for grid in train["G"]}
            if method in TT_METHODS and "tt" not in context:
                context["tt"] = TTDrafts(dataset, train, checkpoint, args.device, methods, log)
            if method in {"wfc", "wfc_route"} and "patterns" not in context:
                start = perf_counter()
                context["patterns"] = pattern_counts(train["G"]).tobytes()
                setup["wfc_pattern_fit_seconds"] = perf_counter() - start
            if method == "wfc_one_example":
                context["single_patterns"] = [pattern_counts(grid[None]).tobytes() for _, grid in exemplars]
            if method == "world_gan":
                for e, (_, grid) in enumerate(exemplars):
                    world[e] = WorldGAN.fit(
                        grid, method_path / f"exemplar_{e}.pt", seed_for(config["seed"], group, e),
                        args.device, config["world_gan"], log,
                    )
                setup["world_gan_fit_seconds"] = [model.state["fit_seconds"] for model in world.values()]
            if setup:
                setup_path = group_path / "setup.json"
                previous = json.loads(setup_path.read_text()) if setup_path.exists() else {}
                atomic_json(setup_path, {**previous, **setup})
        attempts = 1 if method in REFERENCE else config["attempts"]
        # N=1 has no independent candidates within a route. Dispatch routes instead;
        # preserve the per-method/route/slot seeds used by make_proposer.
        if pool is not None and attempts == 1 and method in WFC_METHODS:
            jobs = []
            for (index, wps, objects), exemplar, path in zip(routes, order, paths):
                if path.is_file():
                    continue
                base = seed_for(config["seed"], group, index, METHODS.index(method))
                counts = context["single_patterns"][int(exemplar)] if method == "wfc_one_example" else context["patterns"]
                mask = route_mask(wps, 32) if method == "wfc_route" else None
                job = (counts, weight, seed_for(base, 0), mask, config["wfc"]["max_checks"])
                jobs.append((index, job, wps, objects))
            for index, result, samples in pool.imap_unordered(evaluate_single_job, jobs, chunksize=1):
                selected = result["selected"]["1"]
                if selected["attempt"] is not None:
                    selected.update(raw_copy=air_key(samples["raw_1"]) in copy_keys,
                                    final_copy=air_key(samples["final_1"]) in copy_keys)
                result["search_seconds"] = 0.0
                save_result(method_path / f"{index:04d}.npz", result, samples)
        for (index, wps, objects), exemplar, path in zip(routes, order, paths):
            if path.is_file():
                result = load_result(path)
            else:
                context["search_seconds"] = 0.0
                propose = make_proposer(method, context, index, wps, objects, int(exemplar), world, pool)
                result, samples = route_result(propose, wps, objects, attempts, copy_keys, pool)
                result["search_seconds"] = context["search_seconds"]
                save_result(path, result, samples)
            rows[method][index] = result
        log(f"{method} completed {len(rows[method])} route evaluations")
        if method in TT_METHODS and not set(methods[method_index + 1:]) & TT_METHODS:
            context.pop("tt", None)
    result = {method: summarize(r, rows.get("tt", {})) for method, r in rows.items()}
    atomic_json(group_path / "metrics.json", result)
    return group_path.name, result


def ensure_manifest(path, new):
    # Compare the on-disk JSON types (in particular, waypoint tuples become lists).
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(new)):
            raise ValueError(f"Run settings changed. Choose a new --out directory instead of resuming {path.parent}.")
    else:
        atomic_json(path, new)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/baselines.yaml")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset", choices=("v2", "dreamcubed"), default="v2")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--routes", type=int, help="Override the held-out route count; different counts are different cohorts.")
    parser.add_argument("--attempts", type=int, choices=(1, 16), help="Override the per-route draft budget.")

    parser.add_argument("--smoke", action="store_true", help="Two v2 validation routes and a short GAN fit.")
    parser.add_argument("--tune-wfc", action="store_true")
    parser.add_argument("--wfc-selection", type=Path, help="wfc_tuning.json from the v2 validation sweep.")
    args = parser.parse_args()
    if len(args.methods) != len(set(args.methods)):
        parser.error("--methods must contain distinct names")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment")
    if args.smoke and (args.dataset != "v2" or args.tune_wfc):
        parser.error("--smoke uses the v2 validation split and runs methods directly")
    if set(args.methods) & WFC_METHODS and not (args.tune_wfc or args.wfc_selection):
        args.wfc_selection = ROOT / "configs/baselines_wfc_selection.json"
    return args


def main():
    args = parse_args()
    config = yaml.safe_load(args.config.read_text())
    if args.smoke:
        config.update(routes=2, attempts=1, cpu_workers=1)
        config["world_gan"].update(width=4, steps=1, inner_steps=1, embedding_steps=10)
    if args.smoke and (args.routes is not None or args.attempts is not None):
        raise ValueError("--smoke fixes its validation route count and budget")
    if args.routes is not None:
        if args.routes < 1: raise ValueError("--routes must be positive")
        config["routes"] = args.routes
    if args.attempts is not None:
        config["attempts"] = args.attempts
    if args.workers is not None:
        config["cpu_workers"] = args.workers
    workers = config["cpu_workers"]
    if workers < 1 or config["attempts"] not in (1, 16) or config["library"] < config["attempts"]:
        raise ValueError("Use at least one worker, an attempt budget of 1 or 16, and a library covering the budget")
    if args.dataset == "dreamcubed" and config["routes"] % 5:
        raise ValueError("Dream-Cubed route count must be divisible by five")
    torch.set_num_threads(config["cpu_threads"])
    args.out.mkdir(parents=True, exist_ok=True)
    with exclusive_run(args.out / "run.lock"):
        run(args, config)


def run(args, config):
    workers = config["cpu_workers"]
    if args.tune_wfc:
        ensure_manifest(args.out / "tuning_config.json", dict(seed=config["seed"], **config["wfc"]))
        with (share_pool.make_pool(workers) if workers > 1 else nullcontext()) as pool:
            tune_wfc(config, args.out / "wfc_tuning.json", pool)
        return

    selection = None
    if args.wfc_selection:
        selection = json.loads(args.wfc_selection.read_text())
        if selection["max_checks"] != config["wfc"]["max_checks"]:
            raise ValueError("Run and WFC tuning must use the same solver work limit")
        if (selection["train_sha256"] != digest(DATA / "v2_train.npz")
                or selection["validation_sha256"] != digest(DATA / "v2_val.npz")):
            raise ValueError("WFC settings must be selected with the bundled v2 training and validation splits")
    manifest = dict(
        settings=config, dataset=args.dataset, methods=args.methods, smoke=args.smoke, device=args.device,
        python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
        hardware=torch.cuda.get_device_name() if args.device == "cuda" else platform.processor() or platform.machine(),
        world_gan_source=SOURCE_REVISION, wfc_selection=selection,
    )
    ensure_manifest(args.out / "config.json", manifest)
    if not (args.out / "revision.json").exists():
        atomic_json(args.out / "revision.json", {"git": git_hash()})
    weight = 1.0 if selection is None else float(selection["weight"])
    groups = {}
    with (share_pool.make_pool(workers) if workers > 1 else nullcontext()) as pool:
        for dataset, group, checkpoint in fold_groups(args.dataset, config, args.smoke):
            name, result = evaluate_group(dataset, group, checkpoint, config, args, weight, pool)
            groups[name] = result
            atomic_json(args.out / "metrics.json", dict(groups=groups, equal_weight_mean=average_groups(groups.values())))


if __name__ == "__main__":
    main()
