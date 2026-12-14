"""Audit and tabulate one old benchmark and an exactly matched, separate held-out cohort.

Usage: python scripts/report_paired_baselines.py --runs REF NULL WFC GAN --out DIR
No model execution, no inference on smoke data, and no silent intersection of rows.
"""
import argparse
import csv
import hashlib
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ugen.route import rebuild, separate
from ugen.guarantee_v2 import table_to_objects
from ugen.objects import World
ARCHIVE = ROOT / "results/e5_ladder/20261123-204424"
NAMES = {
    "ours_selftrained": "Route-conditioned TT transformer (self-trained)",
    "ours_base": "Same transformer before self-training",
    "B1_random_detail": "Random training detail (512 TT coefficients)",
    "B4_pca_tokenizer": "Transformer with PCA, before self-training",
    "B3_no_route": "Transformer trained without route conditioning",
    "B2_real_pair": "Held-out level’s own TT detail (reference)",
    "tt": "Route-conditioned TT transformer",
    "random_tt": "Random training detail (512 TT coefficients)",
    "random_raw": "Random raw training layout", "retrieval": "Route-matched training layout",
    "wfc": "WFC, free", "wfc_route": "WFC, route-constrained", "wfc_one_example": "WFC, single exemplar",
    "world_gan": "World-GAN adaptation, reduced CPU fit",
    "route_only": "All-solid start (reference)", "real_pair": "Held-out raw geometry (reference)",
}
def read(path):
    return json.loads(Path(path).read_text())
@lru_cache(maxsize=32)
def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def require(value, msg):
    if not value:
        raise ValueError(msg)
def fingerprint_routes(manifest):
    return [(int(r["index"]), r["waypoints"],r["objects"]) for r in manifest["routes"]]
def read_runs(paths):
    rows, manifests, exemplars, metadata, timings = [], {}, {}, {}, {}
    labels=set()
    for path in paths:
        cfg=read(path/"config.json")
        require(cfg["dataset"]=="v2" and not cfg["smoke"], f"Expected held-out v2 data, not smoke: {path}")
        seed_dirs=sorted(path.glob("v2_seed*"))
        require([p.name for p in seed_dirs]==['v2_seed0','v2_seed1','v2_seed2'],f"Incomplete seed set: {path}")
        require(not labels.intersection(cfg['methods']),"A method was supplied twice")
        labels.update(cfg['methods'])
        metadata[path.name]={'model_config':cfg,'revision':read(path/'revision.json'),
            'output_time_span_seconds':max(0.0,(path/'metrics.json').stat().st_mtime-(path/'config.json').stat().st_mtime)}
        for sd in seed_dirs:
            m=read(sd/"inputs.json"); group=m["group"]
            require(sd.name==f'v2_seed{group}',"Mismatched seed directory")
            routes=fingerprint_routes(m)
            require(len(routes)==len({r[0] for r in routes})==cfg['settings']['routes'],"Missing or duplicate routes")
            signature=[m["train"],m["test"],routes,m['library_rows']]
            if group in manifests:
                require(manifests[group]==signature,f"Unpaired input records for seed {group}")
            manifests[group]=signature
            if m['exemplars']:
                e=(m['exemplars'],[r['exemplar'] for r in m['routes']])
                require(group not in exemplars or exemplars[group]==e,"GAN and WFC exemplars differ")
                exemplars[group]=e
            if (sd/'setup.json').exists(): timings[f'{path.name}/{sd.name}']=read(sd/'setup.json')
            for meth in cfg['methods']:
                for ix,waypoints,object_table in routes:
                    path_cells,_=rebuild(waypoints,32)
                    start, goal,_=separate(path_cells[0],path_cells[-1],32)
                    raw_objects=table_to_objects(np.asarray(object_table))
                    npz=sd/meth/f'{ix:04d}.npz'
                    with np.load(npz,allow_pickle=False) as a:
                        record=json.loads(a['metadata'].item())
                        expected=1 if meth in ('real_pair','route_only') else cfg['settings']['attempts']
                        require(len(record['attempts'])==expected and set(record['selected'])=={str(n) for n in (1,16) if n<=expected},f'Missing slots: {npz}')
                        for b,s in record['selected'].items():
                            n=int(b); raw_count=s['raw_playable_attempts']; passed=s['attempt'] is not None
                            attempts=record['attempts'][:n]
                            selected=min((i for i,r in enumerate(attempts) if r['checker_ok']),key=lambda i:attempts[i]['repair_share'],default=None)
                            require(s['attempt']==selected and sum('raw_playable' in r for r in attempts)==s['generated'] and raw_count==sum(r.get('raw_playable',False) for r in attempts),f'Invalid selection or denominator: {npz}')
                            if passed:
                                raw,final=a[f'raw_{n}'],a[f'final_{n}']
                                _,hit=World(raw,raw_objects).bfs(start,goal)
                                require(s['raw_playable']==(hit is not None) and np.count_nonzero(raw==0)==s['raw_air'],f'Raw reachability or volume changed: {npz}')
                                edits=int(np.count_nonzero(raw!=final)); air=int(np.count_nonzero(final==0))
                                require(raw.shape==final.shape==(32,32,32) and s['checker_ok'] and edits==s['edits'] and air==s['final_air'] and np.isclose(s['repair_share'],edits/max(air,1)),f'Bad selected grid: {npz}')
                            rows.append(dict(method=meth,seed=group,route=ix,budget=n,raw_reachable_attempts=raw_count,
                                generated=s['generated'],passed=passed,edited_voxels=s.get('edits'),
                                final_air=s.get('final_air'),raw_air=s.get('raw_air'),
                                repair_share=s.get('repair_share'),draft_seconds=s['draft_seconds'],
                                repair_seconds=s['repair_seconds'],doors_dropped=s.get('doors_dropped')))
    require('tt' in labels,"A paired TT reference is required")
    require(manifests[0][2]==manifests[1][2]==manifests[2][2],"Expected the same route IDs across the three seeds")
    expected_data=[sha(ROOT/'data/v2_train.npz'),sha(ROOT/'data/v2_test.npz')]
    for group, signature in manifests.items():
        require(signature[:2] == expected_data, f"Data fingerprints changed in seed {group}")
    for p in paths:
        for sd in p.glob('v2_seed*'):
            m = read(sd/'inputs.json')
            if 'tt_basis' in m:
                require(sha(ROOT/'data/basis_v2_R512_M512.pt')==m['tt_basis'] and sha(ROOT/'data/quantizer_v2_M512.npz')==m['tt_quantizer'],"TT basis or quantizer fingerprint changed")
            if 'tt_checkpoint' in m:
                require(sha(ROOT/m['tt_checkpoint'])==m['tt_checkpoint_sha256'],"Archived checkpoint fingerprint changed")
    return rows,metadata,timings,[r[0] for r in manifests[0][2]]
def aggregates(rows):
    cells={}
    for row in rows:
        cells.setdefault((row['method'],row['budget']),[]).append(row)
    summary={}
    for (method,n), records in cells.items():
        passed=[r for r in records if r['passed']]
        result=dict(total=len(records),passed=len(passed),raw=sum(r['raw_reachable_attempts'] for r in records),
                    generated=sum(r['generated'] for r in records), attempted=n*len(records))
        for key in ('repair_share','edited_voxels','raw_air','final_air','doors_dropped'):
            result[key]=float(np.mean([r[key] for r in passed])) if passed else None
        lookup={(r['seed'],r['route']):r for r in cells.get(('tt',n),[]) if r['passed']}
        route_deltas={}
        for r in passed:
            t=lookup.get((r['seed'],r['route']))
            if t is not None: route_deltas.setdefault(r['route'],[]).append(100*(r['repair_share']-t['repair_share']))
        if route_deltas and sum(map(len, route_deltas.values())) == len(records) == len(lookup):
            # Resample complete route clusters, not separate seed draws.
            values=np.array([np.mean(v) for _,v in sorted(route_deltas.items())])
            means=np.random.default_rng(7501).choice(values,(10000,len(values))).mean(axis=1)
            result['paired_difference_pp']={'method_minus_tt':float(values.mean()),'route_clusters':len(values),
                'complete_seed_pairs':sum(map(len,route_deltas.values())),'bootstrap_95':np.percentile(means,[2.5,97.5]).tolist()}
        summary.setdefault(method,{})[str(n)]=result
    return summary
def md_percent(v):
    return '—' if v is None else f'{100*v:.1f}%'
def render(rows, metadata, timings, ids, out):
    summary=aggregates(rows); old=read(ARCHIVE/'metrics.json')['results']
    body=['# Dungeon baselines: one comparison, two test cohorts','',
        'Before repair = the draft has a valid grid route under the supplied objects. After repair = a chosen candidate passed the original run’s witness checker. The archived arrays do not include the final objects and walks for independent replay. Repair share is edited voxels divided by air voxels in the finished dungeon, not the fraction of the entire map edited; it can exceed 100%. N=1 takes the first draft. N=16 picks the passing candidate requiring the smallest share of repair.','',
        '| Cohort | Method | Before repair, N=1 | After repair, N=1 | Mean repair, N=1 | Mean edits, N=1 | Mean final air, N=1 | Mean repair, N=16 |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    old_log=(ARCHIVE/'log.txt').read_text()
    for method in list(NAMES)[:6]:
        group=old[method]
        checks=re.findall(r'\] '+re.escape(method)+r' seed (\d+) \{[^\n]+?checker ok ([0-9.]+)',old_log)
        require(len(checks)==len(group) and all(float(v)==1 for _,v in checks),
                f'Archived checker log does not support the reported fraction for {method}')
        budget=lambda n:np.mean([value[str(n)] for value in group.values()]) if all(str(n) in value for value in group.values()) else None
        body.append(f'| Archived 100 routes × 3 seeds | {NAMES[method]} | not logged | not split* | {md_percent(budget(1))} | — | — | {md_percent(budget(16))} |')
    for method in NAMES:
        if method not in summary:continue
        m=summary[method]['1']; larger=summary[method].get('16',{})
        def fmt(k):return '—' if m[k] is None else f'{m[k]:.0f}'
        body.append(f"| Paired {len(ids)} routes × 3 seeds | {NAMES[method]} | {m['raw']}/{m['attempted']} | {m['passed']}/{m['total']} | {md_percent(m['repair_share'])} | {fmt('edited_voxels')} | {fmt('final_air')} | {md_percent(larger.get('repair_share'))} |")
    body.extend(['','*The archived run reported 100% checker success across the evaluated drafts for every seed, not a separate pre-repair or budget-specific success count. Its 100 routes are not the matched pilot cohort. Do not rank across cohorts. A dash is unavailable or not run, not zero.',
     '',f'The paired test uses **{len(ids)} distinct held-out routes**, each reused for three seeds: '+', '.join(map(str,ids))+'. Same routes, object lists and data fingerprints were verified, not inferred from identical row counts. The TT, raw retrieval and two reference results reuse their saved raw/repaired grids; the transformer was not retrained. The transformer samples 128 TT detail coefficients; the random-TT control decodes all 512 coefficients from a sampled training code. This is not an equal-length tokenizer comparison. The route-matched retrieval method chooses among 1,000 training layouts before repair. The held-out source is a reference, not a deployable generator.',
     '', 'WFC draws from learned local voxel patterns, either freely or forced to respect the input route. Single-exemplar WFC and World-GAN use exactly the same one training layout per seed. The GAN is the repository’s three-class adaptation, not a reproduction of the original Minecraft results.'])
    gan=next((cfg['model_config']['settings']['world_gan'] for cfg in metadata.values() if 'world_gan' in cfg['model_config']['methods']),None)
    if gan:
        body+=['',f"The GAN fit used {gan['steps']} outer iterations per scale at four scales, width {gan['width']}, {gan['inner_steps']} critic/generator update(s) per iteration and {gan['embedding_steps']} embedding steps. This is a CPU-budget diagnostic; the repository’s full setting is width 64, 4,000 iterations and three inner updates. It does not establish the performance of a fully trained World-GAN."]
    body+=['','These are measurements of checker reachability and repair effort, not evidence of player enjoyment or continuous collision correctness. The raw route check was independently rerun for each selected grid; edits and air counts were recounted and every recorded attempt and selection was reconciled. Final replay is the original run’s independent witness-checker result. The CPU repair pass includes a wall-time stopping condition: across-run timings and marginal differences are not controlled hardware comparisons. The supplementary JSON reports paired differences vs TT and descriptive 95% intervals resampled by route; a pilot on these fixed routes cannot establish a general ranking.']
    if all(m in summary for m in ('tt','retrieval','wfc_route','world_gan','wfc_one_example')):
        a,b,c=(summary[k]['1'] for k in ('tt','retrieval','wfc_route'))
        cp=summary['wfc_one_example']['1']
        body += ['', '### What changed when all methods saw the same routes?', '',
            f"1. The transformer did not win every comparison. Selecting a route-matched layout from the training library needed {md_percent(b['repair_share'])} mean repair versus {md_percent(a['repair_share'])} for the transformer. This search sees up to 1,000 candidate layouts before one goes to the repair pass.",
            f"2. Route-constrained WFC reached the goal before repair on {c['raw']}/{c['attempted']} attempts, versus {a['raw']}/{a['attempted']} for the transformer. Yet its mean repair was {md_percent(c['repair_share'])}. A connected draft is not necessarily a draft that needs few edits.",
            f"3. Single-example WFC produced {cp['generated']}/{cp['attempted']} drafts and {cp['passed']} passed after repair. The repair means exclude attempts without a passing output; the completion counts keep those failures visible.",
            '4. These experiments do not answer whether a full-budget World-GAN beats any other method.']
    out.mkdir(parents=True,exist_ok=True)
    (out/'comparison.md').write_text('\n'.join(body)+'\n')
    (out/'summary.json').write_text(json.dumps(dict(route_ids=ids,results=summary,inputs=metadata,setup_seconds=timings,archived_source=str(ARCHIVE.relative_to(ROOT))),indent=2,allow_nan=False)+'\n')
    with (out/'paired-rows.csv').open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(sorted(rows,key=lambda r:(r['method'],r['seed'],r['route'],r['budget'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    rows, meta, timings, ids = read_runs(args.runs)
    render(rows, meta, timings, ids, args.out)
