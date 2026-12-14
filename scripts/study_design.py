"""Immutable cohort and resource policy for the v2 replay study.

This is a *new* comparison. Never treat incomplete controls or historical
aggregates as extra trials. Each (method, seed, route) gets one proposal.
"""
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import yaml

from e_baselines import DATA, ROOT, digest, eligible_rows, read_data, seed_for
from ugen.baselines.benchmark import air_key, route_mask, rank_library
from ugen.route import rebuild, separate

DEFAULT_OUT = ROOT / "results/route_study_v1"
CONFIG = ROOT / "configs/route_study_v1.yaml"
WFC = ("wfc_route", "wfc", "wfc_one_example")
TRANSFORMERS = ("tt", "tt_base", "tt_mismatch")
CONTROLS = ("random_tt128", "random_tt", "random_raw", "retrieval_16", "retrieval",
            "route_only", "real_pair", "world_gan")
METHODS = TRANSFORMERS + CONTROLS + WFC
SOURCES = (
    "scripts/study_design.py", "scripts/matched_study.py", "scripts/e_baselines.py",
    "scripts/e5_ladder.py", "ugen/route.py", "ugen/objects.py", "ugen/checker.py",
    "ugen/guarantee_v2.py", "ugen/cleanup.py", "ugen/share_pool.py",
    "ugen/baselines/benchmark.py", "ugen/baselines/world_gan.py", "ugen/baselines/wfc.py",
    "ugen/tokens.py", "ugen/tokens_v2.py", "ugen/qtt.py", "ugen/fullgraph.py",
    "ugen/model.py", "ugen/voxels.py",
)


def read(path):
    return json.loads(Path(path).read_text())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def path_hash(walk):
    return sha256(np.asarray(walk, dtype="<i2").tobytes()).hexdigest()


def without_overlap(test, train, val, settings):
    """Exclude prior study IDs and exact path or occupancy collisions.

    This is not a novelty guarantee under rotation, translation, or approximate
    similarity. A held-out procedural route is not a new game or a human map.
    """
    rows = eligible_rows(test)
    excluded = {r[0] for r in rows[:100]} | set(settings["pilot_ids"])
    block_paths = {path_hash(w) for d in (train, val) for w in d["WALK"]}
    block_air = {air_key(g) for d in (train, val) for g in d["G"]}
    train_air = {air_key(g) for g in train["G"]}
    block_paths.update(path_hash(test["WALK"][i]) for i in excluded)
    block_air.update(air_key(test["G"][i]) for i in excluded)
    accepted = []
    for j in np.random.default_rng(settings["cohort_seed"]).permutation(len(rows)):
        ix, wps, objects = rows[j]
        path, _ = rebuild(wps)
        key, air = path_hash(path), air_key(test["G"][ix])
        if (ix in excluded or key in block_paths or air in block_air
                or key != path_hash(test["WALK"][ix]) or separate(path[0], path[-1])[2]):
            continue
        accepted.append(dict(index=ix, waypoints=[list(c) for c in wps],
                             objects=objects.tolist(), path_sha256=key, air_sha256=air.hex()))
        block_paths.add(key)
        block_air.add(air)
        if len(accepted) == settings["routes"]:
            break
    check(len(accepted) == settings["routes"], "Not enough distinct, directly reconstructible routes")
    return accepted, train_air


def load_design():
    cfg = yaml.safe_load(CONFIG.read_text())
    check(cfg["routes"] >= 2 and cfg["routes"] % cfg["tt_batch"] == 0, "Need complete paired batches")
    check(cfg["join_attempts"] >= 0 and cfg["library"] >= 16, "Invalid work budget")
    paths = [DATA / f"v2_{split}.npz" for split in ("train", "val", "test")]
    hashes = [digest(path) for path in paths]
    check(hashes == cfg["splits_sha256"], "Unexpected train, validation, or test data")
    selection = read(ROOT / "configs/baselines_wfc_selection.json")
    check(selection["train_sha256"] == hashes[0] and selection["validation_sha256"] == hashes[1],
          "WFC was not tuned on this training and validation split")
    check(selection["weight"] == cfg["wfc_weight"] and selection["max_checks"] == cfg["wfc_max_checks"],
          "WFC must retain the validation-selected settings")
    train, val, test = (read_data(path, ("G", "WALK", "OBJ")) for path in paths)
    rows, copies = without_overlap(test, train, val, cfg)
    weights = [*cfg["tt_v2"], *cfg["tt_base"], "data/basis_v2_R512_M512.pt", "data/quantizer_v2_M512.npz"]
    check(len(cfg["tt_v2"]) == len(cfg["tt_base"]) == 3, "Expected exactly three models of each kind")
    manifest = dict(settings=cfg, methods=list(METHODS), selection=selection, routes=rows,
                    source_sha256={p: digest(ROOT / p) for p in SOURCES},
                    asset_sha256={p: digest(ROOT / p) for p in weights})
    return manifest, train, test, copies


def seed_design(manifest, train, group):
    cfg = manifest["settings"]
    size = len(train["G"])
    exemplar = int(np.random.default_rng(seed_for(cfg["seed"], 4)).permutation(size)[group])
    library = np.random.default_rng(seed_for(cfg["seed"], group, 7)).choice(
        size, cfg["library"], replace=False)
    return dict(seed=group, exemplar=exemplar,
                exemplar_sha256=sha256(train["G"][exemplar].tobytes()).hexdigest(),
                library_rows=library.tolist(),
                routes=[r["index"] for r in manifest["routes"]],
                manifest_sha256=sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest())


def stream(group, route, tag):
    # Separate by intervention family. Members of one family share their random numbers.
    return seed_for(20261212, group, route, tag)


def search_choices(lib, group, ix, wps):
    """Nested route-blind draw, then rank the first 16 or all 1000 by route mismatch."""
    perm = np.random.default_rng(stream(group, ix, 1)).permutation(len(lib))
    req = route_mask(wps, 32)
    # Rank direct, avoiding a 32 MB copy per query. Tie order is the random permutation.
    pos = tuple(np.asarray(list(req)).T)
    needs_air = np.asarray(list(req.values())) == 0
    distances = np.count_nonzero((lib[(slice(None), *pos)] == 0) != needs_air, axis=1)
    return {name: int(perm[np.argmin(distances[perm[:n]])])
            for name, n in (("random_raw", 1), ("retrieval_16", 16), ("retrieval", len(perm)))}


def decode_route(r):
    return r["index"], list(map(tuple, r["waypoints"])), np.asarray(r["objects"], dtype=np.int16)

