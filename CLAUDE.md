# CLAUDE.md

Context for Claude Code working on this repository. Read `README.md` first, then `docs/STATUS.md` (what is left) and
`docs/RESULTS.md` (final numbers). `results/summary.md` is the lab notebook in time order: later sections replace
earlier ones, and everything before "Format bug found on 22 Nov" uses a buggy sampler (superseded).

## The project in five sentences
A small route-first transformer (2.82M parameters, model size "M"; a small transformer, not a language model) writes a
token sequence for a 32³ dungeon: face and depth tokens, up to 32 route waypoints, an object table (2 key/door pairs, 3
chests, 4 hazards), a separator, then detail tokens. Detail tokens are quantised coefficients of a shared quantics
tensor-train (TT) basis (R=512, M=512), ordered coarse to fine; the final pipeline samples and decodes only the first 128.
`ugen/guarantee_v2.py` makes every level playable: cleanup ("connect": remove specks and debris, prune, dig corridors to
the route), lock the route, snap keys and doors to it, place chests, seal door bypasses by min cut, drop doors that cannot
be made necessary, re-check chests, join or fill every sealed-off floor region (`fix_dead_space`: every walkable cell must
be reachable from the start), drop hazard zones with no reachable floor, repair, and replay in `ugen/checker.py`. The quality measure is the **guarantee
share**: cells the guarantee changed divided by open cells (lower is better). Best of N samples N detail versions for one
route and keeps the one with the lowest real guarantee share; the **null** baseline is random real detail (training
levels' codes) under the same rule.

## Code map
| File | Role |
|---|---|
| `ugen/qtt.py` | `TTBasis`: fit, `encode`, `decode_t` (GPU), core-wise `tt_encode` / `tt_decode_logits` for large grids |
| `ugen/tokens.py`, `ugen/tokens_v2.py` | `Quantizer`; `SeqV2` sequence format (`build`, `parse`, sampling masks). Token layout in the docstring |
| `ugen/model.py`, `ugen/train.py` | `LevelTransformer`, `SIZES`; `train`, `val_loss` |
| `ugen/fullgraph.py` | `FullGraphSampler`: the whole sequence as one CUDA graph, Gumbel-max, `prefix`, `share_route`, `stop` (early stop after 128 detail tokens) |
| `ugen/guarantee_v2.py` | The guarantee; returns `(grid, objects, record, witness_walk)` |
| `ugen/share_pool.py` | CPU process pool that runs the guarantee on all N candidates (Windows-safe) |
| `ugen/generator_v2.py` | Training data generator (standalone levels) |
| `ugen/generator_env.py` | E16 caves and towers (objects via `generator_v2.place_objects`); data `make_v2_data.py <split> <n> <env>` |
| `ugen/dreamcubed.py` | E17 Dream-Cubed loader: block names to AIR/SOLID/STAIR, objects on each chunk's floor; data `make_dreamcubed_data.py`, summary `e17_summary.py` |
| `ugen/guarantee_timed.py` | Timed copy of the guarantee built from `guarantee_v2.py` at import (E15 per-step times); never edit it by hand |
| `ugen/generator_chunk.py`, `ugen/generator_long.py` | Endless chunks: built directly (superseded) and cut from long dungeons (final) |
| `ugen/metrics.py`, `ugen/novelty.py`, `ugen/e8.py` | Level stats; variety, copy check, 1-NNA, TPKL, sanity fixtures; E8 object measures |
| `scripts/e3_v2.py` | Train / self-train / evaluate from a YAML config (`configs/`). Most E3-E8 results come from it |
| `scripts/e*.py` | One script per experiment, docstring says what it measures and how to run it |
| `scripts/e15_timing.py` | Timing protocol from a config (`configs/e15_timing.yaml`, `e16_timing.yaml`): every stage, GPU/CPU, N=1/16, batch, chunk |
| `demo/gen_video.html`, `demo/gen_video_data.py` | Generation video (main demo video): one real run of E3l, stage by stage; served by `server.py --no-world` |
| `demo/server.py`, `demo/endless_fps.html` | E18 real-time endless PC demo: chunk server (generate ahead, store tokens + diff on disk) and three.js first-person client |
| `scripts/common.py` | `ROOT` and `Run` (creates `results/<exp>/<timestamp>/` with `config.yaml`, `log.txt`, `metrics.json`) |

Run scripts from `scripts/` (they import `common`): `cd scripts && python -u e3_v2.py ../configs/e3l_keep_selftrain_s0.yaml`.
Config paths are relative to the repo root. When several timestamps exist for one experiment, the latest is current.

## Traps already found (do not rediscover them)
- **`np.load` on `.npz` is lazy**: `d["G"][i]` inside a loop decompresses the whole array every time (a 20,000-step loop
  takes hours). Read arrays once: `d = dict(np.load(f, allow_pickle=True))`.
- **Windows multiprocessing uses spawn.** `scripts/e3_v2.py` runs code at import time, so pools must come from
  `share_pool.make_pool(n)`, which hides `__main__.__file__` from the children. Close pools explicitly at the end.
- **CUDA graph sampler**: one graph per key `(T, detail_T, prefix length, share_route, stop)` and per batch size; the
  prefix excludes BOS. Capture graphs before timing. 6 GB GPU: keep at most two samplers alive.
- **Keep 128 tokens**: sample with `stop = fmt.det_start + 128` and zero decoded codes beyond 128 before `decode_t`. The
  fine tokens are noise (they made isolated air specks). The null keeps all 512 tokens of real detail.
- **Quantiser**: always `data/quantizer_v2_M512.npz` (fitted on the training codes). Do not refit it on other data.
- **Rank best of N by the real guarantee share**, not by tube violations; the null gets the same rule.
- **Chests block their own cell**: a chest is reachable when a horizontal neighbour is reachable.
- **Feature gap fails its sanity check** (scores noise worse than all-rock). Use 1-NNA and TPKL for realism.
- **GPU temperature changes timings by up to 2x.** Time on a cool GPU, one GPU job at a time.
- **`e3_v2.py` options**: `tokenizer: pca` (PCA codes, null stays real TT detail) and `data: <env>` (environment data and its own basis).
- **Checking a log for "done"**: grep for `"] done "` (the line `Run.log` writes at the end); a plain `done` also
  matches "self-training done" and hides a crash in the evaluation (happened once in E17).
- **Dream-Cubed raw files**: load `voxels` and `labels` only, with `allow_pickle=False`; never unpickle their metadata.
  Never commit or share raw or converted chunks (creator forbids redistribution); generated levels may be shown.
- **E18 demo timing needs a real browser window**: the app's browser pane runs at 1-2 fps when hidden and has no
  pointer lock. Measure in a Chrome window with its own profile and `--disable-background-timer-throttling
  --disable-renderer-backgrounding --disable-backgrounding-occluded-windows`, at `?auto=1` (`&shot=20` saves PNGs,
  `&rec=<s>&back=<s>,<chunks>` records a video with a walk-back). Only one client at a time (the player position is shared).
- **Statistics**: paired Wilcoxon per route, pooled over 3 seeds x 100 routes (300 pairs) unless stated.
- **Silent crashes when the GPU is hot** (about 87 C): a run can stop right after loading its model with no error; its
  pool workers then fail with `PermissionError: [WinError 5]`. Check every log for "done" and rerun the step.
- **Any change to the guarantee changes every share**: rerun all experiments that use it (list in `docs/STATUS.md`),
  then `python -u collect_results.py` and update `docs/RESULTS.md` from `results/final_tables.md`.

## Decisions already made (and why)
- Headline pipeline is **connect cleanup + 128 detail tokens + best of N by real share** (model E3l). With the final
  guarantee the model beats the null in connect mode (clearly at N <= 4; at N=16 pooled, and per seed on fresh routes,
  E3n) but **not in plain mode** at 128 or 512 tokens. Paper numbers come from the `e3l_eval_s*`, `e3n_*`, `e6_*`,
  `e5_ladder`, `e8_*`, `e9_*` runs made after the dead-space fix (23 Nov evening); see `results/final_tables.md`.
- Claim TT tokens are **cheaper and scale** (E2, E12), not that they generate better than PCA tokens (tie, E5).
- Endless mode uses the model trained on **chunks cut from long dungeons** (better seams than directly built chunks);
  claim depth control for height changes, hazards and key-door pairs, not for route length.
- Human study dropped (stated as a limitation).
- Plan of 28 Nov 2026 (full list and order in `docs/STATUS.md`): the **version without TT is the PCA tokenizer** (E5
  B4), self-trained like E3l; no VQ-VAE baseline; no full pipeline above 32³ (E12 covers tokenizer scaling). New work:
  timing protocol (E15), caves plus one more procedural environment (E16), Dream-Cubed (E17, download approved), a
  real-time endless **PC** demo in the browser (E18, replaces the E14 Godot demo; no headset version) and a demo video.
  E13 IBM hardware run is dropped. Tarun's tasks are on hold.

## Rules
- **Writing (paper, docs, figures)**: no em-dashes anywhere; never call the model "GPT" (say "small transformer, not a
  language model": the Game AI track excludes LLM work); follow `docs/paper-style-guide.md`; if a venue rule conflicts,
  the venue wins and say so.
- **IBM quantum (E13, dropped)**: if the pilot scripts in `quantum/` are ever run, read the token from the environment
  (`QISKIT_IBM_TOKEN`, or `IBM_QUANTUM_TOKEN`); never write it to a file, log or commit.
- **Dream-Cubed** data is CC BY-NC (plus the map creator's non-commercial condition): download approved on 28 Nov, only
  `human_map_chunks/`; keep the raw files out of git and record the licences in `data/LICENSES.md`.
- **Git**: commit or push only when asked. Never commit data dumps, level `.npz` files or tokens (see `.gitignore`).
- **Results**: append new findings to `results/summary.md` (dated section) and update `docs/RESULTS.md` when a
  paper-facing number changes.
