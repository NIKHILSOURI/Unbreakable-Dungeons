"""E19: one proposal per method, seed and route. Full World-GAN, same repairs and replay as the CPU study.
python -u scripts/e19_baselines.py --smoke
python -u scripts/e19_baselines.py --device cuda [--dataset dreamcubed --out ../e19_maps]
Rerun the same command to resume. Dream-Cubed requires the local E17 folds and weights.
"""
import argparse, csv, hashlib
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import numpy as np
import torch, yaml
from common import git_hash
from e_baselines import (ROOT, DATA, TTDrafts, digest, seed_for, read_data, ensure_manifest, fold_groups,
                         exemplar_sources, eligible_rows)
from study_design import (CONFIG, METHODS, WFC, TRANSFORMERS, SOURCES, stream, search_choices, check,
                          decode_route, load_design, seed_design)
from matched_study import run_wfc
from verify_study import summarize
from ugen import share_pool
from ugen.baselines.benchmark import Draft, air_key, exclusive_run, route_result, save_result, atomic_json
from ugen.baselines.evidence import replay_saved
from ugen.baselines.wfc import pattern_counts
from ugen.baselines.world_gan import WorldGAN
from ugen.route import rebuild, separate
from ugen.dreamcubed import MAPS


def inputs(dataset, group, checkpoint, cfg, smoke):
    if dataset == 'v2' and not smoke:
        design, train, test, copies = load_design()
        split = seed_design(design, train, group)
        routes = list(map(decode_route, design['routes']))
        library = split['library_rows']
    else:
        split = 'val' if smoke else 'test'
        train, test = [read_data(DATA / f'{dataset}_{s}.npz', ('G', 'WALK', 'OBJ')) for s in ('train', split)]
        copies = {air_key(g) for g in train['G']}
        routes, seen = [], set()
        # Some human maps contain repeated routes. Keep one per distinct path within a fold.
        candidates = eligible_rows(test)
        for j in np.random.default_rng(cfg['cohort_seed']).permutation(len(candidates)):
            ix, wp, obj = candidates[j]
            walk, _ = rebuild(wp)
            if tuple(walk) in seen or separate(walk[0], walk[-1])[2]: continue
            if not np.array_equal(walk, test['WALK'][ix]): continue
            seen.add(tuple(walk)); routes.append((ix, wp, obj))
            if len(routes) == (2 if smoke else cfg['routes']): break
        check(len(routes) == (2 if smoke else cfg['routes']), f'{dataset}: too few distinct routes')
        library = np.random.default_rng(seed_for(cfg['seed'], group, 7)).choice(
            len(train['G']), min(len(train['G']), cfg['library']), replace=False).tolist()
    check(len(library) >= 16, 'Need at least 16 training grids')
    base = ROOT / cfg['tt_base'][group] if dataset == 'v2' else checkpoint.with_name('model_seed0.pt')
    exemplars = exemplar_sources(dataset, group, train['G'], cfg['seed'])
    order = np.arange(len(routes)) % len(exemplars)
    np.random.default_rng(seed_for(cfg['seed'], group, 6)).shuffle(order)
    paths = [checkpoint, base, DATA / f'basis_{dataset}_R512_M512.pt', DATA / f'{dataset}_train.npz',
             DATA / f"{dataset}_{'val' if smoke else 'test'}.npz"]
    if dataset == 'v2': paths.append(DATA / 'quantizer_v2_M512.npz')
    manifest = dict(files={str(p.relative_to(ROOT)): digest(p) for p in paths}, library=library,
                    exemplars=[dict(name=name, sha256=hashlib.sha256(grid.tobytes()).hexdigest()) for name, grid in exemplars], assignment=order.tolist(),
                    routes=[dict(index=i, waypoints=w, objects=t.tolist()) for i, w, t in routes])
    return train, test, copies, routes, base, exemplars, manifest


def draw(method, group, j, routes, model, library, test, gan):
    ix, wp, obj = routes[j]
    if method in TRANSFORMERS:
        source, w, t = routes[(j + int(method == 'tt_mismatch')) % len(routes)]
        seed = stream(group, ix, 2)
        return model.sample(w, t, 1, seed)[0], dict(prefix_route=source, draw_seed=seed)
    if method in ('random_tt', 'random_tt128'):
        i = int(np.random.default_rng(stream(group, ix, 4)).integers(model.null_size))
        keep = 128 if method == 'random_tt128' else 512
        return model.decode(model.null_codes([i]), keep)[0], dict(code=i, keep=keep)
    if method in ('random_raw', 'retrieval_16', 'retrieval'):
        i = search_choices(library, group, ix, wp)[method]
        return Draft(library[i]), dict(library_index=i)
    if method == 'real_pair': return Draft(test['G'][ix]), dict(test_row=ix)
    if method == 'route_only': return Draft(np.ones((32,)*3, np.int8)), {}
    check(method == 'world_gan', f'Unknown method {method}')
    seed = stream(group, ix, 5)
    grid = gan.sample(seed)
    return Draft(grid, 'nonfinite_sample' if grid is None else 'generated'), dict(draw_seed=seed)


def group_run(args, cfg, dataset, group, checkpoint, pool):
    train, test, copies, routes, base, exemplars, manifest = inputs(dataset, group, checkpoint, cfg, args.smoke)
    folder = args.out / (f'seed{group}' if dataset == 'v2' else dataset)
    folder.mkdir(exist_ok=True)
    library, order = train['G'][manifest['library']], manifest['assignment']
    ensure_manifest(folder / 'inputs.json', manifest)
    rows, patterns = [], None
    for method in args.methods:
        dest = folder / method
        dest.mkdir(exist_ok=True)
        paths = [dest / f'{ix:04d}.npz' for ix, _, _ in routes]
        todo = [j for j, p in enumerate(paths) if not p.is_file()]
        print(folder.name, method, len(todo), 'new draws', flush=True)
        model = None
        if method == 'world_gan':
            for e, (_, grid) in enumerate(exemplars):
                weights = dest / f'exemplar_{e}.pt'
                record = weights.with_suffix('.json')
                if any(order[j] == e and paths[j].is_file() for j in range(len(routes))):
                    check(record.is_file() and weights.is_file() and
                          yaml.safe_load(record.read_text())['sha256'] == digest(weights),
                          f'Missing or changed GAN checkpoint {weights}')
        if todo and method in TRANSFORMERS + ('random_tt', 'random_tt128'):
            model = TTDrafts(dataset, train, base if method == 'tt_base' else checkpoint, args.device,
                             ['tt'] if method in TRANSFORMERS else ['random_tt'], print)
        if todo and method in ('wfc', 'wfc_route') and patterns is None:
            patterns = pattern_counts(train['G']).tobytes()
        by_example = method in ('world_gan', 'wfc_one_example')
        for e in range(len(exemplars) if by_example else 1):
            jobs = [j for j in todo if not by_example or order[j] == e]
            if not jobs: continue
            grid = exemplars[e][1]
            if method in WFC:
                counts = pattern_counts(grid[None]).tobytes() if by_example else patterns
                run_wfc(dest, [routes[j] for j in jobs], cfg, method, group, counts, copies, pool)
                continue
            gan = None
            if method == 'world_gan':
                weights = dest / f'exemplar_{e}.pt'
                gan = WorldGAN.fit(grid, weights, seed_for(cfg['seed'], group, e), args.device, cfg['world_gan'])
                ensure_manifest(weights.with_suffix('.json'), dict(identity=gan.state['identity'], sha256=digest(weights),
                                                                   fit_seconds=gan.state['fit_seconds']))
            for j in jobs:
                ix, wp, obj = routes[j]
                tic = perf_counter()
                draft, source = draw(method, group, j, routes, model, library, test, gan)
                seconds = perf_counter() - tic
                res, samples = route_result(lambda a, b: [draft], wp, obj, 1, copies, join_attempts=cfg['join_attempts'])
                res['selected']['1']['draft_seconds'] = seconds
                res['source'] = source
                save_result(paths[j], res, samples)
            del gan
        del model
        # Recheck resumed files too. The independent checker needs the actual walk and object table.
        audit = []
        for path, (ix, wp, obj) in zip(paths, routes):
            with np.load(path, allow_pickle=False) as d:
                flags = tuple(air_key(d[k]) in copies for k in ('raw_1', 'final_1')) if 'raw_1' in d else ()
            audit.append((path, method, group, ix, wp, obj, cfg['join_attempts'], True, flags))
        verified = list(map(replay_saved, audit)) if pool is None else pool.map(replay_saved, audit)
        ensure_manifest(dest / 'verified.json', {str(r['route']): r['trace_sha256'] for r in verified})
        rows.extend(verified)
        print(method, 'checked', len(audit), 'slots', flush=True)
    return rows


def totals(rows):
    out = {}
    for m in sorted({r['method'] for r in rows}):
        trials = [r for r in rows if r['method'] == m]
        valid = [r for r in trials if r['passed']]
        gated = [r for r in valid if r['input_pairs']]
        out[m] = dict(attempts=len(trials), completed=len(valid), raw=sum(r['raw_reachable'] for r in valid),
                      gated_attempts=sum(r['input_pairs'] > 0 for r in trials), gated_completed=len(gated),
                      carve=sum(r['lock_gates_preserved'] for r in gated), full=sum(r['final_gates_preserved'] for r in gated),
                      edits=float(np.mean([r['edited_voxels'] for r in valid])) if valid else None)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['v2', 'dreamcubed'], default='v2')
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--smoke', action='store_true', help='Two validation routes, full width, one update per scale')
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    if a.device == 'cuda' and not torch.cuda.is_available(): p.error('No CUDA device in this PyTorch environment')
    if a.workers < 1 or len(set(a.methods)) != len(a.methods): p.error('Use positive workers and distinct methods')
    if a.smoke and a.dataset != 'v2': p.error('Smoke runs use v2 validation data')
    if a.out is None:
        a.out = ROOT / 'results' / ('smoke_e19' if a.smoke else 'e19_v2')
        if a.dataset == 'dreamcubed': a.out = ROOT / 'data' / 'dreamcubed_raw' / 'e19'

    cfg = yaml.safe_load(CONFIG.read_text())
    cfg['world_gan'] = yaml.safe_load((ROOT / 'configs/baselines.yaml').read_text())['world_gan']
    if a.smoke: cfg['world_gan'].update(steps=1, embedding_steps=10)
    groups = fold_groups(a.dataset, cfg, a.smoke)
    if a.dataset == 'dreamcubed':
        for dataset, _, path in groups:
            required = [DATA / f'dreamcubed_{name}.npz' for name in MAPS]
            required += [DATA / f'{dataset}_{s}.npz' for s in ('train', 'test')] + [DATA / f'basis_{dataset}_R512_M512.pt']
            if not path or not path.with_name('model_seed0.pt').exists() or not all(f.exists() for f in required):
                p.error(f'Missing {dataset} data or models. Run make_dreamcubed_data.py and the six E17 TT fits first.')
    torch.set_num_threads(2)
    a.out.mkdir(parents=True, exist_ok=True)
    sources = (*SOURCES, 'scripts/e19_baselines.py', 'ugen/baselines/evidence.py', 'scripts/verify_study.py')
    with exclusive_run(a.out / 'run.lock'):
        ensure_manifest(a.out / 'settings.json', dict(settings=cfg, methods=a.methods, dataset=a.dataset, smoke=a.smoke,
            torch=str(torch.__version__), numpy=np.__version__, device=a.device,
            gpu=torch.cuda.get_device_name() if a.device == 'cuda' else None,
            source={k: digest(ROOT / k) for k in sources}))
        if not (a.out / 'revision.json').exists(): atomic_json(a.out / 'revision.json', dict(git=git_hash()))
        rows, per_group = [], {}
        with (share_pool.make_pool(a.workers) if a.workers > 1 else nullcontext()) as pool:
            for dataset, group, path in groups:
                part = group_run(a, cfg, dataset, group, path, pool)
                rows.extend(part); per_group[str(group)] = totals(part)
        report = dict(smoke=a.smoke, dataset=a.dataset, groups=per_group, totals=totals(rows))
        if a.dataset == 'v2' and not a.smoke and all(r['completed'] for r in report['totals'].values()):
            report['paired'] = summarize(rows, sorted({r['route'] for r in rows}), methods=a.methods)
        tmp = a.out / 'rows.tmp'
        with tmp.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
        tmp.replace(a.out / 'rows.csv')
        atomic_json(a.out / 'metrics.json', report)
        for method, stats in report['totals'].items(): print(method, stats)
        print('Saved', a.out)


if __name__ == '__main__':
    main()
