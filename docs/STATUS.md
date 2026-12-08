# Status and remaining work (28 Nov 2026)

Deadlines: FDG 2027 abstract and metadata **4 Jan 2027**, full paper **11 Jan 2027** (EasyChair, ACM single column, up
to 16 pages without references, double anonymised). Spec: `docs/spec/Unbreakable_Dungeons_Technical_Spec_v5.md`.

Plan agreed on 28 Nov 2026 (Nikhil). Experiments start about 30 Nov. Tarun's tasks are on hold for now; Nikhil and
Claude do everything below.

## What the paper will show
1. Every level is playable (done: E7, E8).
2. TT version against the version without TT (PCA tokens), same model, guarantee, best of N and self-training (task 1).
3. Robustness across environments: dungeons, caves, a third procedural type, and real human-built Dream-Cubed levels
   (tasks 3 and 4).
4. Timing of every stage, for both versions and every environment (task 2).
5. A real-time endless dungeon you walk through on a PC, with chunks generated ahead of the player and stored on disk
   (task 5), shown in a video (task 6).

## Paired baseline benchmark

Run from the repository root. The smoke run uses two validation routes and one training step at each World-GAN scale.
Use it to check setup and replay. Its scores are only a pipeline check.

```bash
python -m pytest -q tests/test_baselines.py
python -u scripts/e_baselines.py --smoke --out results/smoke_baselines
python -u scripts/e_baselines.py --dataset v2 --device cuda --out results/baselines_v2
```

For a full paired CPU comparison of retrieval and the bundled TT checkpoints, run the following command.

```bash
python -u scripts/e_baselines.py --dataset v2 --device cpu \
  --methods tt random_tt random_raw retrieval route_only real_pair --out results/baselines_v2_cpu
```

For Dream-Cubed, follow the E17 data setup below. Build the six folds with
`python -u scripts/make_dreamcubed_data.py 1500`. Restore each fold's TT basis and self-trained checkpoint from its
matching E17 run or rerun the six TT configs on CUDA.

```bash
for fold in 0 1 2 3 4 5; do
  python -u scripts/e3_v2.py "configs/e17_tt_f${fold}.yaml" || break
done
python -u scripts/e_baselines.py --dataset dreamcubed --device cuda --out results/baselines_dreamcubed
```

Rerun the same command and output directory to reuse completed route files and resume World-GAN at its last completed
scale. Use a new output directory when changing the experiment settings. Keep Dream-Cubed source data, generated grids,
and fit checkpoints local. Each fold records the source of its five training exemplars and gives each 20 of its 100
held-out routes. The v2 run uses 100 fixed test routes across the three bundled TT seeds.

The default WFC weight is frozen in `configs/baselines_wfc_selection.json`. Reproduce the validation sweep with
`python -u scripts/e_baselines.py --tune-wfc --out results/baselines_wfc_tuning`. To use the resulting file, pass it
via `--wfc-selection` with a fresh run directory.

The results record attempt and replay failures, repair share and absolute edits, open volume, exact air-mask matches
against the training split, and per-method timing. The copy metric here checks exact air-mask matches, while the E17
copy metric allows shifts and partial overlap. Index scans are recorded in both draft time and the retrieval search
column. Each comparison with TT uses the routes that passed for both methods, with the pair count and overall
completion alongside it. An all-solid draft and the held-out geometry serve as single-attempt references.

During drafting, TT gets the route and objects. Retrieval and route-constrained WFC get the route's air and support
requirements. Random draws, free WFC, and World-GAN use geometry alone. Every method gets the same route and
objects for repair and replay.

World-GAN uses the paper's coarse-to-fine residual generator, adversarial and reconstruction losses, and weighted
skip-gram embeddings. The port uses a 26-neighbor context on our converted voxel classes, direct 3D interpolation of
the embeddings, and local checkpoints. The benchmark also runs WFC on the exact same exemplars. See the
[World-GAN paper](https://arxiv.org/abs/2106.10155) and
[source revision](https://github.com/Mawiszus/World-GAN/tree/6e09278c5cef5d40f4faae37e22f92899c88113f).

## Remaining work, in order
| # | Task | Time | Target |
|---|---|---|---|
| 1 | Self-train the without-TT (PCA) version | done 29 Nov | `docs/RESULTS.md` 7a |
| 2 | E15 timing protocol | done 29 Nov | `docs/RESULTS.md` 5b |
| 3 | E16 more procedural environments | done 29 Nov | `docs/RESULTS.md` 7b |
| 4 | E17 Dream-Cubed (real human-built data) | done 29 Nov | `docs/RESULTS.md` 7c |
| 5 | E18 real-time endless dungeon, PC demo | done 29 Nov | `docs/RESULTS.md` 6b |
| 6 | Demo videos | done 29 Nov | main: generation video `results/gen_video/20261129-181837/generation_video.mp4`; also the walk `results/e18_demo/20261129-170458/demo_e18.mp4` |
| 7 | Drop E13 IBM from the docs | done 28 Nov | |
| 8 | The paper | about 3 weeks | abstract 4 Jan, paper 11 Jan |

### 1. Self-train the without-TT (PCA) version (done 29 Nov)
Result: tie with TT at N <= 4; at N >= 16 TT keeps a small edge over the null that PCA does not. Table in
`docs/RESULTS.md` section 7a, details in `results/summary.md` (Task 1). Runs `pca_selftrain_s*`, `pca_e3n_s*`,
`e6_bestofn_pca_s*`, `e6_variety_pca`; chain `scripts/run_task1.sh`.
The version without TT is the PCA tokenizer from E5 (B4): same transformer, format, quantiser rule, guarantee and best
of N, with 128 dense PCA columns instead of TT coefficients. It was never self-trained, so today it can only be compared
with our model before self-training. Fix that.
- Inputs (on Nikhil's disk, not in git): `results/e5_ladder/20261122-230124/model_B4_pca_seed{0,1,2}.pt` and
  `data/basis_v2_pca128_fit4000.pt`. If lost, `scripts/e5_ladder.py` rebuilds both (about 90 min).
- Self-train exactly like E3l (`configs/e3l_keep_selftrain_s*.yaml`: same rounds, ranked by the real guarantee share).
  Check first whether `scripts/e3_v2.py` can load a PCA basis; if not, add the smallest option that does.
- Evaluate like the TT model: E3l-style (original routes), E3n-style (fresh routes), E6 best of N at N = 1, 4, 16, 64,
  and E6 variety (copies, 1-NNA, TPKL). 3 seeds x 100 routes, paired Wilcoxon.
- Done when: one table with TT, PCA and the null, both versions self-trained, plus basis size and GPU memory for each.
- Expected result: a tie on quality (as at equal recipe in E5), with TT far smaller (E2) and able to scale (E12). Report
  whatever comes out.

### 2. E15 timing protocol (done 29 Nov)
Result: `docs/RESULTS.md` section 5b; `scripts/e15_timing.py <config>` (TT, PCA, endless chunk; per-step guarantee times
from `ugen/guarantee_timed.py`). CPU rows used 100 levels x 3 repeats, not 500. The demo row (task 5) is still to add.
Extend `scripts/speed_v3.py` and `scripts/e11_cpu.py` (or one new `scripts/e15_timing.py`) and reuse it for every later
task.
- Stages timed separately: token sampling, decode, each guarantee step (cleanup, lock, objects, sealing, door drop, chest
  re-check, dead space, hazard drop, repair), checker replay, total.
- Settings: GPU and CPU (2 threads); one dungeon at N=1; best of 16 (12 CPU workers); batch of 500 (tokens only); one
  endless chunk. Both versions (TT and PCA). Later: every environment (tasks 3 and 4) and the demo (task 5).
- Protocol: idle machine, one GPU job at a time, warm-up and CUDA graphs captured before timing, 500 levels per row,
  median and p95, 3 repeats; log GPU temperature and clock (`nvidia-smi`) before and after each row and start only below
  about 60 C. The laptop GPU changes timings by up to 2x when hot.
- Also record: basis size (numbers and MB), peak GPU memory, CPU memory.
- Done when: one timing table per setting, written by the script to `metrics.json`, and `collect_results.py` picks it up.

### 3. E16 more procedural environments (done 29 Nov: caves and towers)
Result: `docs/RESULTS.md` section 7b, details in `results/summary.md` (Task 3). Generators `ugen/generator_env.py`; data
`data/{caves,towers}_{train,val,test}.npz`; runs `e16_{caves,towers}_s*`, `e16_env`, `e16_timing`. Not done: PCA versions
of the environments and the optional mixed model.
Show the same pipeline works beyond dungeons. Two new generators, same voxel format (AIR / SOLID / STAIR), same route
and object table, so the guarantee and checker need no change.
- **Caves**: organic, noise-carved open spaces, no rectangular rooms, uneven floors.
- **Towers or mazes** (pick one when starting): towers are tall and stair-heavy, mazes are narrow corridors with many
  dead ends. Either stresses the guarantee differently from dungeons.
- Per environment: `ugen/generator_<env>.py`, data 20,000 / 1,000 / 1,000 with fixed seeds, checked through the guarantee
  (real levels should need almost no change, as dungeons do at 0.4%).
- Tokens: reuse the dungeon TT basis and also fit one on the environment; report both (reuse tests whether the basis
  transfers). Same for PCA if time allows.
- Train one model per environment with the same hyperparameters and recipe (base model, self-training, 128 tokens).
- Evaluate: model against the null (N = 1 and 16, 3 seeds), playability 100%, realism (1-NNA, TPKL), timing (task 2).
- Optional, only if time is left: one mixed model with an environment token.
- Done when: an environments table (dungeons, caves, third type) and one generated grid figure per environment.

### 4. E17 Dream-Cubed: real human-built data (done 29 Nov)
Done: 6 maps, about 8,350 usable chunks, leave-one-map-out (6 folds), TT and PCA models per fold, E2 on fold 0,
timing rows, summary `results/e17_summary/`. Numbers in `docs/RESULTS.md` 7c. Reproduce from `scripts/`:
`python -u make_dreamcubed_data.py 1500`, then `bash run_task4.sh` (about 6 h). The plan as written before the run:
The biggest gap a reviewer will see: every result so far is on procedural data. Nikhil approved the download on 28 Nov.
- Download only `human_map_chunks/` from `huggingface.co/datasets/dream-cubed/DreamCubedHuman` (about 1.72 GB of raw
  32³ `.npz` chunks with Minecraft block ids; not the 131 GB processed folder). Write the loader on
  `DreamCubedHumanSample` first. Licence CC BY-NC 4.0 plus the map creator's non-commercial condition: record both in
  `data/LICENSES.md`. Keep the raw files out of git.
- Map block ids to AIR / SOLID / STAIR (spec 2.1), keep chunks with a walkable route, aim for 3,000+ usable chunks.
- Leave-one-map-out split (6 maps, 6 folds), not random test chunks.
- No objects in Dream-Cubed: structure only. Run E2 (TT vs PCA rate-distortion) and the E3-style best-of-N evaluation
  for both versions (task 1), plus timing (task 2).
- Suggested start: adapt `scripts/make_v2_data.py` for the conversion, then `scripts/e2_rd.py` and a config for
  `scripts/e3_v2.py` pointing at the new data.
- Done when: Dream-Cubed rows in the TT vs PCA table and the environments table, per fold and averaged.

### 5. E18 real-time endless dungeon, PC demo (done 29 Nov)
Done: 30-minute walk with no stall, numbers in `docs/RESULTS.md` 6b. Run: `python -u demo/server.py --port 8766`, open
`http://localhost:8766/` (Play, or `?auto=1`); report `python -u demo/e18_report.py`. The plan as written before:
A first-person walk through an endless dungeon in the browser, generated live. PC only (no headset version).
- **Server** `demo/server.py`: loads the endless model (`results/e9_chunks_long/20261123-115403/model_chunk.pt`), uses
  the chunk loop from `scripts/e9_endless.py` (prefix, decode, stitch, guarantee), and keeps 2 to 3 chunks generated
  ahead of the player in a background thread (one chunk takes about 270 ms). Python standard library HTTP is enough; add
  FastAPI only if needed.
- **Storage on disk**: each chunk saved as its tokens (about 300 per chunk) plus the cells the guarantee changed, so a
  chunk reloads exactly; compare against storing the final voxels (32 KB per chunk). Walking back loads chunks from disk
  instead of generating them again.
- **Client** `demo/endless_fps.html`: three.js (r128, as in `demo/viewer_template.html`), pointer lock, WASD and mouse,
  gravity, collision with voxels, walking up stairs; one merged mesh per chunk; fog and lighting; unload chunks far
  behind the player; keys, doors, chests and hazards drawn; a HUD (toggle) with ms per chunk, buffer depth and fps.
- **Measure**: request-to-visible latency per chunk, buffer underruns (stalls) per 10-minute walk, fps, disk size per
  chunk, server and browser memory. Feed these into the timing tables (task 2).
- Done when: a 30-minute walk with no stall, the numbers logged in `results/e18_demo/<timestamp>/`.

### 6. Demo video (done 29 Nov)
Main video (Nikhil, 29 Nov: show generation, not play): `demo/gen_video.html` replays one real run of the final
model (E3l, synthetic dungeons) stage by stage: route tokens, object table, detail tokens decoded after each token
(blobs that split), decode, best of 16 with shares, guarantee changes, finished dungeon in the viewer style with the
checker's walk. Data `python -u demo/gen_video_data.py 1`; serve `python -u demo/server.py --port 8767 --no-world`;
record `http://localhost:8767/gen_video.html?rec=1` (84 s, 1080p60; `?t=<s>` holds one moment). The walk video below
is the secondary one.
Done: recorded from the page itself (`?auto=1&rec=160&back=80,7`: canvas plus HUD, no OBS), converted with ffmpeg
to `results/e18_demo/20261129-170458/demo_e18.mp4` (160 s, 1080p60). The plan as written before:
- Record the PC demo with OBS at 1080p and 60 fps, 2 to 3 minutes: walk, descend levels, a key and door, the HUD
  numbers for a few seconds, walking back into stored chunks.
- Anonymised for review: no names, GitHub URL, file paths or user names on screen.
- Keep the video file out of git.

### 7. E13 IBM quantum hardware run: dropped (28 Nov)
The method is quantum-inspired (tensor trains) and runs on classical hardware; a hardware run adds nothing to the claims.
`quantum/` stays in the repo as pilot code only.

### 8. The paper
- Final numbers: `docs/RESULTS.md`. Figures: `results/figures/` (F3 generated grid, F4 share vs steps, F5 ladder, F6
  rate-distortion, F6b scaling, F7 share vs N, F8 endless chain, F9 bond spectra, F10 bond truncation), redrawn by
  `scripts/make_figures.py`. New: TT vs PCA table, environments table and grids, timing table, demo stills.
- Citations checked so far: `paper/refs_missing.bib`.
- Style: `docs/paper-style-guide.md`. No em-dashes; never "GPT" (small transformer, not a language model).
- Limitations to state: no human study (the A* bot walk stands in, spec 11.7); TT tokens tie PCA tokens on quality
  (their advantage is size and scaling); plain mode (no cleanup) does not beat the null; no VQ-VAE tokenizer comparison
  (the version without TT is PCA); the full pipeline runs at 32³ only (E12 scales the tokenizer, not generation).
- Anonymised code link (for example anonymous.4open.science) and anonymised video for the review.
- The Li FDG'26 regime-map paper (5 pages, PCG Workshop archive, no human study) is a weak precedent for skipping a
  human study at the main track.

## Dropped (with reason)
| Item | Reason |
|---|---|
| Human study | Needs participants and likely ethics approval; stated as a limitation |
| E13 IBM quantum hardware run | Decided 28 Nov: the method is quantum-inspired, no hardware run needed |
| E14 Godot demo | Replaced by the browser PC demo (task 5), which reuses the paper's code |
| Headset (VR) version of the demo | Decided 28 Nov: PC demo only |
| VQ-VAE tokenizer as the version without TT | Decided 28 Nov: the PCA tokenizer is the without-TT version; one line in limitations |
| Full pipeline at 64³ and 128³ | Decided 28 Nov: E12 already shows the tokenizer scaling; we do not claim 128³ generation |
| Exit-face masking during sampling (spec 6.3) | The model writes an allowed exit itself in 93-95% of chunks; the rest get an exit cell appended |
| Directly built endless chunks | Replaced by chunks cut from long dungeons (better seams) |
| Plain mode as a claim | With the final guarantee it loses to the null at both 128 and 512 tokens |
| Feature gap as a realism metric | Fails the all-rock sanity check |

## Known loose ends
- Every experiment that uses the guarantee was rerun after the dead-space fix (23 Nov evening): E2, E3l/E3i evals, E3n,
  E5, E4, E6 and variety, E7 (100,000 cases), E8, E9, E11. E10 and E12 do not use the guarantee. If tasks 3 to 5 need a
  guarantee change, every one of these must be rerun (`bash run_rerun_deadspace.sh`).
- Two runs stopped silently on a hot GPU and were rerun (E3i seed 1, E9 chains); see CLAUDE.md.
- `results/summary.md` keeps superseded numbers in time order; `docs/RESULTS.md` is the clean list.
- E5 baselines B3 (no route) and B4 (PCA) were not self-trained; task 1 fixes B4.
- The seam metric separates real from glued seams only weakly (0.035 vs 0.044).
- `fix_dead_space` stops joining after a 0.15 s time budget, so the guarantee's output can depend on CPU speed and
  load (found 29 Nov on noise grids). Consider an iteration budget before any final rerun.
- E18 runs `20261129-162700` and `-162836` are short start-up tests. In the 30-minute run (`-163100`) the chunk
  files on disk were overwritten by their metadata (bug, fixed); its sizes and exact-reload checks were taken before
  that, and the disk-reload timing comes from the video run (`-170458`).
- E16 towers: 2.3% of generated levels (N=16) nearly copy a training level.
- E17 Dream-Cubed: 38-89% of generated chunks (N=16) are near-copies of a training chunk (real held-out: about 30%);
  the N=16 mean share favours the null (tail of hard routes) while the median and per-route wins favour the model.
- `ugen/e8.py` crashed when a route ends on its start cell (one Dream-Cubed level, 29 Nov); fixed by skipping the
  path count there. No earlier result changes: before the fix such a level stopped the run.

## How to reproduce (from `scripts/`)
| Experiment | Command | Time (RTX 3060 Laptop) |
|---|---|---|
| Data | `python -u make_v2_data.py train 20000` (also `val 1000`, `test 1000`) | minutes |
| Base model + self-training + eval (E3d/E3l) | `python -u e3_v2.py ../configs/e3l_keep_selftrain_s0.yaml` (s1, s2) | about 15 min per seed from the E3d base |
| Evaluate the final model (paper numbers, F3, viewer) | `python -u e3_v2.py ../configs/e3l_eval_s0.yaml` (s1, s2); plain at 512: `e3i_eval_s*.yaml` | 2 min per seed |
| Fresh routes (E3n) | `python -u e3_v2.py ../configs/e3n_fresh_deadspace_s0.yaml` (s1, s2) | 1 min per seed |
| Everything that uses the guarantee, in one go | `bash run_rerun_deadspace.sh` (progress in `results/rerun_progress.txt`), then `python -u collect_results.py` and `python -u build_final_scenes.py` | about 3 h |
| E2 rate-distortion | `python -u e2_rd.py ../configs/e2_rd.yaml` | minutes to an hour (3 fit sets) |
| E4 steps | `python -u e3_v2.py ../configs/e4_steps_s0.yaml` (s1, s2) | about 16 min per seed |
| E5 ladder | `python -u e5_ladder.py ../configs/e5_ladder.yaml` | about 90 min |
| E6 best of N + variety | `python -u e3_v2.py ../configs/e6_bestofn_before_s0.yaml` (and `after`, seeds 0-2), then `python -u e6_variety.py` | about 1 h |
| E7 fuzz | `python -u e7_fuzz.py 100000 12` | about 12 min |
| E8 objects | `python -u e3_v2.py ../configs/e8_objects_s0.yaml` (s1, s2) | 1 min per seed |
| E17 Dream-Cubed (6 folds, TT + PCA, E2, timing, summary) | `python -u make_dreamcubed_data.py 1500`, then `bash run_task4.sh` | about 6 h |
| E18 demo, 30-minute walk + report | `python -u demo/server.py --port 8766`, a Chrome window on `http://localhost:8766/?auto=1`, then `python -u demo/e18_report.py` | 30 min |
| E9 endless (final) | `bash run_e9c.sh` (cut-chunk data, fine-tune, depth test, chains), then `python -u e9_seams.py` | about 45 min |
| E10 bonds | `python -u e10_bonds.py [n_fit] [n_test]` | about 1 min |
| E11 speed | `python -u speed_v3.py <model.pt> [n_levels] [keep]` and `python -u e11_cpu.py <model.pt>` | minutes |
| E12 scaling | `python -u e12_scaling.py [n_train] [n_test] [16,32,64,128]` | about 2 h (128³ PCA) |
| One dungeon, every stage | `python -u show_one.py <seed>` | 30 s |
| Figures | `python -u make_figures.py` | 1 min |

Each run writes `results/<experiment>/<timestamp>/`. Check the script docstring for arguments. Most `run_*.sh` files are
the overnight chains: they wait for an earlier run's log before starting, so run the commands above instead
(`run_e9c.sh` has no wait and can be run directly).
