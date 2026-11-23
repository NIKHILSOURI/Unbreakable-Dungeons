# Status and remaining work (23 Nov 2026)

Deadlines: FDG 2027 abstract and metadata **4 Jan 2027**, full paper **11 Jan 2027** (EasyChair, ACM single column, up
to 16 pages without references, double anonymised). Spec: `docs/spec/Unbreakable_Dungeons_Technical_Spec_v5.md`.

## Remaining work

### 1. Dream-Cubed: real human-built data (spec 3.3, E2 on Dream-Cubed, gate 9 Dec)
The biggest gap a reviewer will see: every result so far is on procedural data.
- Download only `human_map_chunks/` from `huggingface.co/datasets/dream-cubed/DreamCubedHuman` (about 1.72 GB of raw
  32³ `.npz` chunks with Minecraft block ids; not the 131 GB processed folder). Write the loader on
  `DreamCubedHumanSample` first. Licence CC BY-NC 4.0 plus the map creator's non-commercial condition: record both in
  `data/LICENSES.md`.
- Map block ids to AIR / SOLID / STAIR (spec 2.1), keep chunks with a walkable route, aim for 3,000+ usable chunks.
- Leave-one-map-out split (6 maps, 6 folds), not random test chunks.
- No objects in Dream-Cubed: structure only. Run E2 (TT vs PCA) and the E3-style best-of-N evaluation on it.
- Suggested start: adapt `scripts/make_v2_data.py` for the conversion, then `scripts/e2_rd.py` and a config for
  `scripts/e3_v2.py` pointing at the new data.

### 2. E13: IBM quantum hardware side check (spec 13; optional, off the critical path)
- Scripts in `quantum/` come from the pilot (v1 basis, `stage1_32.pkl` from `pilot_code/run32.py`). Test with
  `python quantum/run_on_ibm.py --fake` first. Porting to the v2 basis is needed only if the paper wants v2 numbers.
- Token from the environment only (`QISKIT_IBM_TOKEN` or `IBM_QUANTUM_TOKEN`); never in a file. Uses the authors'
  IBM quota: agree before running.

### 3. E14: demo game (spec 14, Tarun)
- Godot was not installed on Nikhil's machine. The spec plans a FastAPI server (`demo/server.py`) that returns the next
  chunk; the endless model is `results/e9_chunks_long/20261123-115403/model_chunk.pt` and `scripts/e9_endless.py` shows
  the chunk loop (prefix, decode, stitch, guarantee). The web viewer in `demo/` is a fallback for screenshots.

### 4. The paper
- Final numbers: `docs/RESULTS.md`. Figures: `results/figures/` (F3 generated grid, F4 share vs steps, F5 ladder, F6
  rate-distortion, F6b scaling, F7 share vs N, F8 endless chain, F9 bond spectra, F10 bond truncation), redrawn by
  `scripts/make_figures.py`.
- Citations checked so far: `paper/refs_missing.bib`.
- Style: `docs/paper-style-guide.md`. No em-dashes; never "GPT" (small transformer, not a language model).
- Limitations to state: no human study (the A* bot walk stands in, spec 11.7); procedural data only until Dream-Cubed;
  TT tokens tie PCA tokens at equal columns; plain mode (no cleanup) does not beat the null.
- The Li FDG'26 regime-map paper (5 pages, PCG Workshop archive, no human study) is a weak precedent for skipping a
  human study at the main track.

## Dropped (with reason)
| Item | Reason |
|---|---|
| Human study | Needs participants and likely ethics approval; stated as a limitation |
| Exit-face masking during sampling (spec 6.3) | The model writes an allowed exit itself in 93-95% of chunks; the rest get an exit cell appended |
| Directly built endless chunks | Replaced by chunks cut from long dungeons (better seams) |
| Plain mode as a claim | With the final guarantee it loses to the null at both 128 and 512 tokens |
| Feature gap as a realism metric | Fails the all-rock sanity check |

## Known loose ends
- Every experiment that uses the guarantee was rerun after the dead-space fix (23 Nov evening): E2, E3l/E3i evals, E3n,
  E5, E4, E6 and variety, E7 (100,000 cases), E8, E9, E11. E10 and E12 do not use the guarantee.
- Two runs stopped silently on a hot GPU and were rerun (E3i seed 1, E9 chains); see CLAUDE.md.
- `results/summary.md` keeps superseded numbers in time order; `docs/RESULTS.md` is the clean list.
- E5 baselines B3 (no route) and B4 (PCA) were not self-trained; compare them with "ours before self-training".
- The seam metric separates real from glued seams only weakly (0.035 vs 0.044).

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
| E9 endless (final) | `bash run_e9c.sh` (cut-chunk data, fine-tune, depth test, chains), then `python -u e9_seams.py` | about 45 min |
| E10 bonds | `python -u e10_bonds.py [n_fit] [n_test]` | about 1 min |
| E11 speed | `python -u speed_v3.py <model.pt> [n_levels] [keep]` and `python -u e11_cpu.py <model.pt>` | minutes |
| E12 scaling | `python -u e12_scaling.py [n_train] [n_test] [16,32,64,128]` | about 2 h (128³ PCA) |
| One dungeon, every stage | `python -u show_one.py <seed>` | 30 s |
| Figures | `python -u make_figures.py` | 1 min |

Each run writes `results/<experiment>/<timestamp>/`. Check the script docstring for arguments. Most `run_*.sh` files are
the overnight chains: they wait for an earlier run's log before starting, so run the commands above instead
(`run_e9c.sh` has no wait and can be run directly).
