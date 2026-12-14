"""Recompute denominators, pairings and discrete replays from immutable saved study records."""
from contextlib import nullcontext
import csv
import hashlib
import io
import json

import numpy as np
import torch

from e_baselines import TTDrafts, digest, eligible_rows, seed_for
from study_design import (ROOT, METHODS, WFC, TRANSFORMERS, check, read, decode_route,
                          load_design, seed_design, search_choices, stream)
from ugen.baselines.benchmark import air_key
from ugen.baselines.evidence import replay_saved
from ugen.baselines.world_gan import SOURCE_REVISION
from ugen import share_pool
from ugen.voxels import SOLID


CONTRASTS = [
    ("tt", "tt_base"), ("tt", "tt_mismatch"), ("tt", "random_tt128"),
    ("tt", "random_tt"), ("tt", "random_raw"), ("retrieval", "tt"),
    ("retrieval_16", "tt"), ("retrieval_16", "random_raw"), ("retrieval", "retrieval_16"),
    ("wfc_route", "wfc"), ("wfc_route", "tt"), ("random_tt128", "random_tt"),
]


def paired(rows, a, b, field, *, draws=10000):
    """Equal-weight route bootstrap: three paired draws stay together.

    No imputation or silent restriction: inference requires all three complete
    seed pairs at every target. Mismatched prompts re-use the next test route,
    so only give a descriptive difference for that intervention.
    """
    groups = {}
    for r in rows:
        if r["method"] not in (a, b):
            continue
        key = r["route"], r["seed"]
        cell = groups.setdefault(key, {})
        check(r["method"] not in cell and r["passed"], f"Incomplete pair: {key} {a} vs {b}")
        cell[r["method"]] = r[field]
    routes = sorted({key[0] for key in groups})
    check(routes and len(groups) == len(routes) * 3 and all(set(cell) == {a, b} for cell in groups.values())
          and all((route, seed) in groups for route in routes for seed in range(3)), "Unpaired inference rows")
    diffs = np.array([[groups[ix, seed][a] - groups[ix, seed][b] for seed in range(3)] for ix in routes])
    values = diffs.mean(axis=1)
    result = dict(routes=len(values), mean=float(values.mean()), seed_means=diffs.mean(axis=0).tolist(),
                  lower=int(np.sum(values < 0)), ties=int(np.sum(values == 0)), higher=int(np.sum(values > 0)))
    if "tt_mismatch" not in (a, b):
        samples = np.random.default_rng(7501).choice(values, (draws, len(values))).mean(axis=1)
        result["interval95"] = np.percentile(samples, [2.5, 97.5]).tolist()
    return result


def summarize(rows, targets, *, methods=METHODS):
    expected = {(m, s, ix) for m in methods for s in range(3) for ix in targets}
    check(len(rows) == len(expected) and {(r["method"], r["seed"], r["route"]) for r in rows} == expected,
          "Missing, duplicate or extra method/route/seed")
    result = {}
    for method in methods:
        all_rows = [r for r in rows if r["method"] == method]
        valid = [r for r in all_rows if r["passed"]]
        check(valid, f"No finished outputs for {method}")
        stats = dict(attempts=len(all_rows), generated=sum(r["generated"] for r in all_rows),
                     raw_reachable=sum(r["raw_reachable"] for r in all_rows), passed=len(valid),
                     statuses={k: sum(r["status"] == k for r in all_rows)
                               for k in sorted({r["status"] for r in all_rows})})
        for field in ("edited_voxels", "repair_per_100", "final_air", "route_errors",
                      "off_route_edits", "witness_moves", "raw_air", "lock_edits"):
            v = [r[field] for r in valid]
            stats[field] = dict(mean=float(np.mean(v)), median=float(np.median(v)),
                                p90=float(np.percentile(v, 90)))
        for field in ("input_pairs", "retained_pairs", "necessary_pairs", "exact_pairs", "raw_copy", "final_copy"):
            stats[field] = sum(r[field] for r in valid)
        gated = [r for r in valid if r["input_pairs"]]
        stats.update(gated_outputs=len(gated), lock_reachable=sum(r["lock_reachable"] for r in valid),
                     lock_gates_preserved=sum(r["lock_gates_preserved"] for r in gated),
                     final_gates_preserved=sum(r["final_gates_preserved"] for r in gated),
                     lock_necessary_pairs=sum(r["lock_necessary_pairs"] for r in valid))
        for k in ("draft_seconds", "repair_seconds"):
            stats[k] = float(np.median([r[k] for r in all_rows]))
        result[method] = stats
    contrasts = {}
    for a, b in CONTRASTS:
        if a not in methods or b not in methods:
            continue
        name = f"{a}-minus-{b}"
        if any(result[m]["passed"] != result[m]["attempts"] for m in (a, b)):
            contrasts[name] = {"status": "not estimable on all target pairs"}
            continue
        contrasts[name] = {k: paired(rows, a, b, k)
                           for k in ("repair_per_100", "edited_voxels", "raw_reachable")}
    return dict(routes=len(targets), seeds=3, proposals=len(rows), verified_walks=sum(r["passed"] for r in rows),
                contrasts=contrasts, conditions=result)


def check_source(method, seed, order, routes, cfg, source, raw, choices, train, test, null_rows):
    ix = routes[order][0]
    if method in TRANSFORMERS:
        batch = cfg["tt_batch"]
        ref = routes[(order + int(method == "tt_mismatch")) % len(routes)][0]
        expected = dict(prefix_route=ref, batch_row=order % batch,
                        batch_seed=stream(seed, order - order % batch, 2), tokens=source["tokens"])
    elif method in ("random_tt", "random_tt128"):
        slot = int(np.random.default_rng(stream(seed, ix, 4)).integers(len(null_rows)))
        expected = dict(training_row=null_rows[slot], tokens=source["tokens"])
    elif method in ("random_raw", "retrieval", "retrieval_16"):
        training_row = choices[ix][method]
        check(np.array_equal(raw, train["G"][training_row]), "Search output differs from its training grid")
        expected = dict(training_row=training_row)
    elif method in WFC:
        expected = dict(draw_seed=stream(seed, ix, 3))
    elif method == "world_gan":
        expected = dict(draw_seed=stream(seed, ix, 5))
    elif method == "real_pair":
        expected = dict(test_row=ix)
        check(np.array_equal(raw, test["G"][ix]), "Held-out reference was substituted")
    elif method == "route_only":
        expected = {}
        check(np.all(raw == SOLID), "Solid reference was substituted")
    else:
        raise ValueError(method)
    check(source == expected, f"Unpaired draw/plan: {method}, seed {seed}, route {ix}")
    if "tokens" in source:
        tokens = np.asarray(source["tokens"])
        check(tokens.shape == (512 if method == "random_tt" else 128,)
              and tokens.dtype.kind in "iu" and 0 <= tokens.min() <= tokens.max() < 16, "Invalid TT code")


def jobs(out, manifest, train, test, copies, full, *, methods=METHODS):
    routes = list(map(decode_route, manifest["routes"]))
    targets = {r[0] for r in routes}
    cfg = manifest["settings"]
    null_rows = [ix for ix, _, _ in eligible_rows(train)][:2000]
    decoder = TTDrafts("v2", train, None, "cpu", ["random_tt"], print)
    check({p.name for p in out.glob("seed*") if p.is_dir()} == {"seed0", "seed1", "seed2"},
          "Expected exactly three seed directories")
    for seed in range(3):
        d = out / f"seed{seed}"
        design = seed_design(manifest, train, seed)
        check(read(d / "inputs.json") == design, f"Seed {seed} does not match the frozen design")
        observed = {f.name for f in d.iterdir() if f.is_dir()}
        check(set(methods) <= observed <= set(METHODS), f"Wrong method set: {d}")
        fit = read(d / "world_gan/fit.json")
        expected = dict(grid=design["exemplar_sha256"], shape=[32] * 3, seed=seed_for(cfg["seed"], seed, 0),
                        settings=cfg["world_gan"], revision=SOURCE_REVISION)
        check(fit["identity"] == expected and digest(d / "world_gan/weights.pt") == fit["sha256"],
              "Incorrect GAN fit or exemplar")
        library = train["G"][design["library_rows"]]
        choices = {ix: {name: design["library_rows"][j] for name, j in search_choices(library, seed, ix, wps).items()}
                   for ix, wps, _ in routes}
        for method in methods:
            folder = d / method
            check({p.name for p in folder.glob("*.npz")} == {f"{ix:04d}.npz" for ix in targets},
                  f"Incomplete or extra cells: {folder}")
            decoded = []
            for pos, (ix, wps, obj) in enumerate(routes):
                path = folder / f"{ix:04d}.npz"
                with np.load(path, allow_pickle=False) as f:
                    source = json.loads(f["metadata"].item())["source"]
                    raw = f["raw_1"] if "raw_1" in f else None
                    copy_flags = (air_key(raw) in copies, air_key(f["final_1"]) in copies) if raw is not None else None
                check_source(method, seed, pos, routes, cfg, source, raw, choices, train, test, null_rows)
                if "tokens" in source:
                    decoded.append((source, raw))
                yield path, method, seed, ix, wps, obj, cfg["join_attempts"], full, copy_flags
            if decoded:
                # Decode in the same batch shape as inference to avoid changing FP reduction order.
                batch = cfg["tt_batch"] if method in TRANSFORMERS else 1
                for begin in range(0, len(decoded), batch):
                    part = decoded[begin:begin + batch]
                    q = np.array([s["tokens"] for s, _ in part])
                    keep = q.shape[1]
                    if method not in TRANSFORMERS:
                        ids = [null_rows.index(s["training_row"]) for s, _ in part]
                        check(np.array_equal(decoder.null_codes(ids)[:, :keep], q), "Mismatched random code")
                    drafts = decoder.decode(np.pad(q, ((0, 0), (0, 512 - keep))), keep)
                    check(all(np.array_equal(x.grid, g) for x, (_, g) in zip(drafts, part)),
                          f"Stored TT codes do not decode to saved geometry: {folder}, batch {begin}")


def write_frozen(path, content):
    """A rerun is a check, not permission to bless an edited spreadsheet."""
    if path.exists():
        check(path.read_bytes() == content, f"Derived file changed: {path}")
    else:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(content)
        tmp.replace(path)


def verify(out, full=False, workers=1):
    torch.set_num_threads(1)
    manifest, train, test, copies = load_design()
    check(manifest == read(out / "design.json"), "Design, source, split or weight hash changed")
    records = jobs(out, manifest, train, test, copies, full)
    context = share_pool.make_pool(workers) if workers > 1 else nullcontext()
    rows = []
    with context as pool:
        items = map(replay_saved, records) if pool is None else pool.imap(replay_saved, records, chunksize=5)
        for i, r in enumerate(items, 1):
            rows.append(r)
            if i % 300 == 0:
                print(f"audited {i} proposals", flush=True)
    summary = summarize(rows, [r["index"] for r in manifest["routes"]])
    table = io.StringIO()
    writer = csv.DictWriter(table, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    output = out / "report"
    output.mkdir(exist_ok=True)
    encoded = table.getvalue().encode()
    write_frozen(output / "rows.csv", encoded)
    summary.update(rows_sha256=hashlib.sha256(encoded).hexdigest(),
                   design_sha256=digest(out / "design.json"))
    write_frozen(output / "summary.json", (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode())
    if full:
        write_frozen(output / "repair-replay.json", (json.dumps(dict(rows_sha256=summary["rows_sha256"],
                     exact_repairs=summary["verified_walks"]), indent=2) + "\n").encode())
    print(f"Verified {len(rows)} proposals and {summary['verified_walks']} walks; full repair replay: {full}")
    return summary

