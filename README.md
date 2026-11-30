# Unbreakable Dungeons

Guaranteed-playable 3D dungeons (32 x 32 x 32 voxels) from a small route-first transformer that writes quantum-inspired
tensor-train (TT) tokens. Target: FDG 2027, Game AI track (abstract 4 Jan 2027, full paper 11 Jan 2027).
Authors: Nikhil and Tarun.

The pipeline, in one line: the model writes a route and objects first, then 128 TT detail tokens; the tokens decode into
voxels; a guarantee step locks the route, places keys, doors, chests and hazards, seals door bypasses and replays the
level in an independent checker. Best of 16 picks the version the guarantee had to change least.

![One dungeon, every stage](results/one_dungeon/one_dungeon.png)

## Where things stand (28 Nov 2026)

| Status | Item |
|---|---|
| Done | E2, E4 to E12, chest, door and dead-space fixes with every guarantee experiment rerun, fresh-route check, endless mode with chunks cut from long dungeons, figures F3 to F10 |
| Done 29 Nov | Version without TT (PCA tokens) self-trained (7a), timing protocol E15 (5b), caves and towers E16 (7b), Dream-Cubed real human-built levels E17 (7c), real-time endless PC demo E18 and its video (6b) |
| Remaining | Writing the paper |
| Dropped | Human study (stated as a limitation), E13 IBM quantum hardware run, E14 Godot demo (replaced by E18), VQ-VAE baseline, full pipeline above 32³, exit-face masking |

Details: [`docs/STATUS.md`](docs/STATUS.md) (what is left and how to do it) and [`docs/RESULTS.md`](docs/RESULTS.md)
(final numbers for the paper). [`results/summary.md`](results/summary.md) is the full lab notebook, in time order; later
sections replace earlier ones where they disagree.

## Headline results

| Claim | Evidence |
|---|---|
| Every level is playable, with no sealed-off rooms | 100,000 fuzz cases, 0 failures (E7); every floor cell reachable from the start (real levels: 99%); 300/300 levels with keys in order, every door necessary, every chest reachable (E8) |
| One sample from our model is worth about 3 random real samples | Repair share 20.0% vs 32.3% at N=1, 10.4% vs 10.9% at N=16 (E6, 300 routes); on fresh routes 21.3% vs 31.3% (p = 4e-10) and 10.3% vs 11.2% (p = 2e-6) (E3n) |
| TT tokens are far cheaper than PCA | 5 to 18 times fewer stored numbers at equal quality (E2); at 128³ a 9.4M-number TT basis beats a 1.6-billion-number PCA basis that does not fit the 6 GB GPU (E12) |
| Fast | 110 ms per dungeon, 237 ms for best of 16, 473 dungeons per second batched, RTX 3060 Laptop (E11) |
| Endless mode | 20/20 chains of 100 chunks replay; seams close to real cut seams (0.042 vs 0.035); the entrance prefix lowers repair (14.9% vs 19.1%); a depth token steers height changes, hazards and key-door pairs (E9) |

## Quick start

```bash
pip install -r requirements.txt          # Python 3.11, CUDA GPU (tested on an RTX 3060 Laptop, 6 GB)
python -m pytest -q tests                # 22 tests, about 1 minute
cd scripts
python -u show_one.py 2                  # one fresh dungeon, every stage -> results/one_dungeon/
python -u make_figures.py                # redraw F3-F10 from the logged results -> results/figures/
```

Open `demo/dungeon_viewer.html` in a browser for a 3D viewer of generated dungeons. For the real-time endless dungeon
(E18), run `python -u demo/server.py --port 8766` and open `http://localhost:8766/` (WASD and mouse, or Auto walk).

## Data and access

The repository is private: ask Nikhil for a collaborator invite, then clone it. The clone (about 140 MB) already holds
the data and the final models; every file is under GitHub's 100 MB limit, so Git LFS is not needed.

```bash
git clone https://github.com/NIKHILSOURI/Unbreakable-Dungeons.git
```

| In the clone | Files |
|---|---|
| Standalone levels (train 20,000 / val 1,000 / test 1,000) | `data/v2_train.npz`, `data/v2_val.npz`, `data/v2_test.npz` |
| Endless chunks cut from long dungeons (train 20,000 / test 1,000) | `data/chunklong_train.npz`, `data/chunklong_test.npz` |
| Pilot (v1) sets for E0 | `data/v1_*.npz` |
| TT basis and training quantiser (needed to decode any level) | `data/basis_v2_R512_M512.pt`, `data/quantizer_v2_M512.npz` |
| Basis for the 3D viewer export and `show_one.py` | `data/viewer_basis_fit_on_train.pt` |
| Final models | see "Final models" below |
| Run logs, metrics, figures | `results/` |

Each `.npz` holds `G` (levels, int8, 0 air / 1 solid / 2 stair), `S` and `T` (start and goal cells), `OBJ` (object
table: KEY1, DOOR1, KEY2, DOOR2, 3 chests, 4 hazards; columns present, z, y, x, size, type) `WALK` (witness walks) and `FLOORS` (floor count);
chunk sets add `FACE`, `EXIT`, `DEPTH` and, for cut chunks, `LID`, `IDX`, `ROT` (source dungeon, position, rotation).
Load with `d = dict(np.load(path, allow_pickle=True))` (indexing a lazy `.npz` inside a loop is very slow).

| Not in the clone | How to get it back |
|---|---|
| Pilot basis `basis_v1_R1024_M1024.pt` (62 MB, E0) and PCA basis `basis_v2_pca128_fit4000.pt` (49 MB, E5) | Rebuilt automatically, with fixed seeds, by `scripts/e0_pilot.py` and `scripts/e5_ladder.py` when missing |
| Level dumps, galleries, non-final models (E4, E5 baselines, smoke runs) | Rerun the experiment; commands in [`docs/STATUS.md`](docs/STATUS.md) |
| Any dataset above, if lost | Fixed seeds: `python -u make_v2_data.py train 20000` (also `val 1000`, `test 1000`); `python -u e9_chunks.py 6000 long` rebuilds the cut chunks (it then also fine-tunes the endless model) |
| Dream-Cubed (real human-built data) | Not downloaded yet. From Hugging Face `dream-cubed/DreamCubedHuman`, only `human_map_chunks/` (about 1.7 GB); licence CC BY-NC 4.0. Steps in [`docs/STATUS.md`](docs/STATUS.md) |

## Layout

| Folder | What is in it |
|---|---|
| `ugen/` | The library: TT basis (`qtt.py`), tokens and sequence format (`tokens.py`, `tokens_v2.py`), model (`model.py`), whole-sequence CUDA-graph sampler (`fullgraph.py`), guarantee (`guarantee_v2.py`, `route.py`, `objects.py`, `checker.py`, `cleanup.py`), generators (`generator_v2.py`, `generator_chunk.py`, `generator_long.py`), metrics (`metrics.py`, `novelty.py`, `e8.py`) |
| `scripts/` | One script per experiment (`e2_rd.py` ... `e12_scaling.py`, `e3_v2.py` for training and evaluation from a config), figures, viewer export, chain runners (`run_*.sh`) |
| `configs/` | YAML configs for `e3_v2.py`; paths are relative to the repo root |
| `data/` | Datasets (fixed seeds), the training TT basis `basis_v2_R512_M512.pt` and quantiser `quantizer_v2_M512.npz` |
| `results/` | One folder per run (`results/<experiment>/<timestamp>/` with `config.yaml`, `log.txt`, `metrics.json`); final models; `figures/`; `summary.md` |
| `demo/` | 3D web viewer (`viewer_template.html`, `build_viewer.py`, built `dungeon_viewer.html`); E18 endless demo (`server.py`, `endless_fps.html`, `e18_report.py`) |
| `quantum/` | Pilot Qiskit scripts for an IBM hardware run (E13, dropped; kept as reference) |
| `pilot_code/` | The original CPU pilot, kept unchanged as a reference |
| `derisk_pilot/` | The 21 Nov GPU de-risk script and logs |
| `paper/` | Bibliography additions (`refs_missing.bib`); the paper itself is not started |
| `docs/` | Status, final results, spec v5, project description v5, paper style guide |

## Final models (in the repo)

| Model | Path |
|---|---|
| Final standalone model, 3 seeds (E3l: 128 detail tokens, self-trained; evaluated in `results/e3l_eval_s*`) | `results/e3l_keep_selftrain_s{0,1,2}/*/model_seed*_selftrain.pt` |
| Plain-mode model at 512 tokens, 3 seeds (E3i) | `results/e3i_share_s{0,1,2}/*/model_seed*_selftrain.pt` |
| Base models before self-training (E3d) | `results/e3d_m512/*/model_seed*.pt` |
| Endless model (chunks cut from long dungeons) | `results/e9_chunks_long/20261123-115403/model_chunk.pt` |

Other models (E4, E5 baselines, smoke runs) and large per-run outputs (level dumps, galleries) are not in git; every run
can be repeated from its script or config, see [`docs/STATUS.md`](docs/STATUS.md).

## Working with Claude

[`CLAUDE.md`](CLAUDE.md) holds the context Claude Code needs to continue: how the code fits together, the conventions,
the traps already found, and the writing rules for the paper.
