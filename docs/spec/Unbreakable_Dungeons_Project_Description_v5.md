# Unbreakable Dungeons: Project Description (v5)

**Working title:** Unbreakable Dungeons: Guaranteed-Playable 3D Level Generation in Tensor-Train Token Space
**Alternative title:** Who Built This Dungeon? Tensor-Train Tokens, Playability Guarantees, and Blame Accounting for 3D Levels
**Target:** FDG 2027 (Melbourne, 21 to 24 June 2027), Game AI track (procedural content generation, not LLM work)
**Deadlines (AoE):** metadata and abstract Mon 4 Jan 2027; full paper Mon 11 Jan 2027 (we submit Sun 10 Jan); notification 1 Mar 2027; Late-Breaking Work and Demos 8 Mar 2027
**Format:** ACM single column, anonymised. v4 said "up to 16 pages plus references"; FDG 2026 used an 8,000-word limit. Re-check the 2027 rule on fdg2027.org/authorinformation.html before writing (its https certificate failed in our tools on 21 Nov; the dates above match the search-indexed author page and the ISPR call of 28 Sep 2026).
**Team:** Nikhil (model), Tarun (data, testing, demo)
**Version:** v5, 21 Nov 2026. Replaces v4 (20 Nov). Companion: `Unbreakable_Dungeons_Technical_Spec_v5.md`.

---

## 0. What changed from v4, and why

v4 had four weak points a reviewer would hit: (1) the projection step was untested at 128 numbers, (2) "the tensor train is just PCA" had no answer at 32³, (3) the speed claim was CPU-only and mixed batched and single-level numbers, (4) the guarantee could look like "a good carver plus a mediocre model". On 21 Nov we ran three GPU de-risk tests on the pilot code (`derisk_pilot/`: script, logs, `results.json`; one run each, v1 data, no objects) and changed the plan to match what they showed. All three numbers that v5 leans on (U1, U3, U4) must be reproduced with 3 seeds on v2 data before they go in the paper.

| # | Change | v4 | v5 | Evidence or reason |
|---|---|---|---|---|
| U1 | **"Not PCA" answer** | "Parity at 32³; 4.7× at 64³ only" | **Rate-distortion comparison: TT matches PCA-128 at about 10× less memory at 32³** (1.28M vs 12.6M numbers); at equal memory TT keeps far more of the level (IoU 0.685 vs 0.131 at 0.38M numbers) | De-risk test B (Section 6.2). v4 compared at rank 1,024, which the levels do not need |
| U2 | **Default basis rank** | R = 1,024 (13.2M numbers) | **R = 256 (1.28M numbers)**, same quality within noise | Test B: R = 256, 512, 1,024 all within 0.01 IoU |
| U3 | **Projection** | Core of C2, gate 2 Dec | **Demoted to a reported negative result.** It finds a solution for 99% of levels but rewrites 43% of the open space; carving changes 3.1% | Test A (Section 6.3). The basis is global, so any edit in token space spreads over the whole level |
| U4 | **New way to make the model do the work** | none besides projection | **Best-of-N on the GPU** (sample N detail continuations for the same route, keep the one with the fewest broken route cells) **plus self-training** on the model's own best samples, both compared against a best-of-N random-detail null | Test C: best-of-16 share 3.87% against a same-N null of 6.60%; best-of-64 reaches 2.96%, the real-pair floor (Section 6.4). Self-training precedent: Torrado et al. 2019 |
| U5 | **GPU-first pipeline** | CPU numbers, "GPU expected under 5 ms" | Sampling, decode, best-of-N, lock and a **batched GPU flood-fill validator** all on the GPU; CPU kept as the reference and a second timing row | Test C: 4.6 ms per level for the tokens and 0.04 ms for decoding at batch 500; training 3,274 steps in 95 s |
| U6 | **Speed wording and batch-1 fix** | "About 30 ms per level" | Always two numbers: **single-level latency** and **batched throughput**, GPU and CPU. New 1 to 2 day task: CUDA graphs or `torch.compile` for batch 1 | Measured batch-1 latency is 1.28 s (launch overhead); v4's 24 ms was a batch-500 average |
| U7 | **Scaling experiment** | 64³ size table only | **64³ and 128³** rate-distortion and memory table; dense PCA at 128³ needs about 3.2 GB in fp32 for the basis alone. Stretch: one 64³ generation run | Makes the TT advantage concrete where PCA cannot follow |
| U8 | **Dream-Cubed** | "Under 80 GB", random test split | **Only the raw 1.72 GB `human_map_chunks/`**; **leave-one-map-out** over the 6 maps | One creator, 6 maps: a random split would leak near-duplicates |
| U9 | **Endless chunks** | "learned 3D chunks chained with a guarantee" as a headline | Kept, but the chain guarantee is stated as a **corollary**; the new measured claim is **control**: the depth token changes difficulty (route length, hazards, floors) | The chain proof is one line; reviewers will not count it as a contribution. Control is a named open problem (Bultrini and Wootton 2025) |
| U10 | **IBM hardware run** | gated task, first window about 1 Dec | **Off the critical path.** Simulator and noise-model table only, unless a free day appears | Frees about 2 person-days; the paper does not depend on it |
| U11 | **Human-study precedent** | "Li 2026 was accepted at FDG without a human study" | Removed. Li 2026 is a **PCG workshop** paper at FDG 2026, not a main-track paper | Verified on the PCG workshop database |
| U12 | **Related work** | 16 entries | Adds Scaffold Diffusion (NeurIPS 2025), Li 2026 regime map (PCG workshop), Wootton et al. 2025 quantum reservoir level generation, constrained adversarial networks and semantic loss, Torrado et al. 2019 bootstrapping, Shu et al. 2021 endless Mario with repair, Mawhorter and Mateas 2010 chunk-based generation, Latorre 2005 and "entanglement across scales" (2025) for the per-link analysis | Section 16 |
| U13 | **Acceptance estimate** | 60 to 66% | **45 to 60%** if the core results reproduce (Section 14) | v4 numbers assumed projection worked |
| U14 | **Schedule** | 72 person-days for 70 available | **About 70 person-days**: projection at scale (6 days) and IBM (2 days) removed; GPU pipeline (4), batch-1 fix (1.5), best-of-N and self-training (3), rate-distortion and scaling (4) added; demo cut to 2 days | Section 12 |

---

## 1. The idea in one paragraph

We make 3D game dungeons that can **always be finished**, at a few milliseconds per level in batches on a laptop GPU.

1. A small transformer (not a language model) first writes the **winning route**: start, keys, doors, goal.
2. It then writes the objects (chests, fire, poison).
3. Last, it writes the rest of the dungeon as 128 **quantum-inspired tensor-train tokens**, rough blobs first and detail last.
4. On the GPU it writes **several versions of the detail for the same route at once** and keeps the one that already fits the route best.
5. A guarantee step carves only what is still blocked, proves the route walkable, and saves a **witness walk** that a separate checker replays.
6. Each dungeon's exit becomes the next dungeon's entrance, so they chain into **endless dungeons**, and a depth token makes later chunks harder.
7. For every level we report **how much the guarantee had to fix**, against honest baselines, so "100% playable" is measured, not just claimed.

---

## 2. Why this matters

- **Learned level generators break levels.** MarioGPT reaches about 88% playable in 2D. In 3D, our own model without a route made 0 of 200 playable.
- **"Looks right" is not "playable".** Our squeezed levels kept 98.7% of cells right, yet 0 of 40 were playable: one missing start cube or stair breaks a level.
- **Carving a path afterwards is easy, but hides the real question:** did the model build the level, or did the fixer? Few papers measure this. Constraint-based and repair methods (Zhang et al. 2020, Sturgeon) guarantee playability in 2D, and a 2025 overview of PCG via machine learning still lists hard-constraint satisfaction as open.
- **Games need speed, small downloads and endless content.** A generator that runs on the player's own GPU, ships a 5 MB basis, makes the next chunk long before the player needs it, and never runs out is directly useful to developers.
- **Quantum and tensor-network PCG has stayed small.** Wootton (FDG 2020), quantum reservoir level generation (2025), and the Bultrini and Wootton roadmap (CoG 2025), which lists quality checks and control as open problems. We bring tensor-network maths to normal hardware, with checked quality and control.

---

## 3. How it works (simple version)

### 3.1 What a level is

- A box of **32 × 32 × 32 = 32,768 blocks**. Each block is air, wall or stairs.
- **Gameplay objects** sit on top: 2 keys, 2 doors, up to 3 chests, up to 4 fire or poison zones. They are kept as their own tokens because single-block objects get blurred away when squeezed.

### 3.2 The pipeline

| Step | What happens | Where | Who |
|---|---|---|---|
| 1. Data | Generator v2: playable dungeons (2 to 3 floors, stairs, keys, doors, chests, hazards) and long dungeons cut into chained chunks. Dream-Cubed: human-built Minecraft chunks (structure only), leave-one-map-out. | CPU, once | Tarun |
| 2. Winning route | Shortest walk start → key 1 → door 1 → key 2 → door 2 → goal, kept at its turning points. | CPU, once | Tarun |
| 3. Tokens | One shared tensor-train basis (TT-PCA, rank 256) turns the structure into 128 tokens, rough blobs first. | GPU fit in seconds | Nikhil |
| 4. One transformer | Writes about 250 tokens: route, objects, detail. KV cache; temperature dial; in endless mode it also reads the entrance and a depth token. | GPU | Nikhil |
| 5. Best-of-N | For the same route, write N detail versions in one batch (N = 16 by default), decode only the route cells, keep the version with the fewest broken route cells. No edit is made: the kept level is still fully written by the model. | GPU | Nikhil |
| 6. Guarantee | Carve what is still blocked (provably enough), keep danger off the route, make doors truly necessary, repair if the route crosses itself, save a witness walk that a separate checker replays. Validation is a batched GPU flood fill. | GPU, CPU for rare repairs | Tarun + Nikhil |
| 7. Self-training | Add the model's own best-of-N levels (only those that needed little carving) to the training data and fine-tune, so a single sample needs less fixing. | GPU | Nikhil |
| 8. Chain | Stitch each chunk's border to the previous one; the chain stays playable forever; depth raises difficulty. | GPU | Nikhil |

### 3.3 From blocks to a game

Unchanged from v4: each block type is swapped for a ready-made 3D piece in Godot (floor tiles, walls, staircases, keys, doors, chests, fire), with torches added by simple rules. It is for the talk and the video, not a research claim. In v5 it is a 2-day task (plain blocks are the fallback).

---

## 4. What the paper contributes

| # | Contribution | Proof in the paper |
|---|---|---|
| C1 | A **tensor-train tokenizer** for 3D voxel levels that **matches PCA quality at about 10× less memory** at 32³ and **scales to 64³ and 128³** where a dense basis does not fit a laptop GPU; its links separate the level by scale. | Rate-distortion curve against PCA (3 seeds, 2 datasets); 64³ and 128³ memory and quality table; per-link spectra and cut-one-link ablation |
| C2 | **Always playable, mostly by the model**: a guarantee cascade (best-of-N selection, self-training, local carve with a proof, repair) with keys, doors and danger, a witness walk per level and an independent checker. Includes the negative result that global token-space projection rewrites the level. | Proposition with proof; share removed at each stage against a best-of-N random-detail null; projection table |
| C3 | **Endless, controllable dungeons**: learned 3D chunks that read their entrance and a depth token; the chain is playable by construction and difficulty follows depth. | 100-chunk chains × 20 seeds, seam scores, depth-to-difficulty correlation, ms per chunk |
| C4 | **"Who built this dungeon?"** accounting: how much the model wrote against how much the guarantee wrote, with scores an all-rock level cannot fool, on procedural and human-built data. | Baseline ladder, 3 seeds with cluster-bootstrap intervals, leave-one-map-out on Dream-Cubed |

**Theme hook.** The FDG 2027 theme is "Bending, Breaking, Blaming". The guarantee share is a blame split between the learned model and the hand-written guarantee, and the cascade says which stage took the blame. One paragraph in the introduction.

---

## 5. What is new, said honestly

| Claim | Status |
|---|---|
| Tensor-train tokenizer for game levels | New: no prior use found (searched 21 Nov) |
| TT matches PCA at about 10× less memory at 32³ | Measured once in the pilot; must reproduce with 3 seeds on v2 and Dream-Cubed |
| Learned 3D chunks chained with a playability guarantee and depth control | None found; closest are endless 2D Mario with repair (Shu et al. 2021) and Dream-Cubed's endless worlds without playability |
| Best-of-N plus self-training to reduce repair | The techniques are known (generate-and-test, bootstrapping). New: measuring how much of the guarantee they remove, against a null with the same N |
| Fixing playability by projection in token space | Tried; it works mathematically but rewrites the level. Reported as a finding, not claimed as a method |
| Learned generator plus hard guarantee | Exists in 2D (Zhang et al. 2020, Sturgeon). Ours: 3D, keys and doors, witness walk, GPU milliseconds |
| Route first, then detail | A design choice (HDPCG, MarioGPT), not a contribution |

---

## 6. Evidence so far

### 6.1 Pilot (v4, 32³, 2 CPU cores, no objects)

| Result | Value |
|---|---|
| New levels playable after the guarantee | 100% (500 of 500) |
| Guarantee share at 3,274 fixed training steps | 6.84%, against 9.81% for random detail |
| Levels needing the staircase repair | 5.2% |
| Real route + its own real detail (best our tokens allow) | 3.0% |
| Routes copied from training | 0% |
| Repair stress test | 0 failures in 7,983 random cases |
| Model without a route | 0 of 200 playable |

### 6.2 De-risk test B, 21 Nov: tensor train against PCA at equal memory

v1 data, basis fitted on 2,000 levels, 200 test levels, one run, real route locked on top. "Lock share" = open blocks the carve changed (lower = the basis kept more).

| Basis | Numbers stored | Open-space IoU | Lock share |
|---|---|---|---|
| PCA, 4 columns | 0.39M | 0.131 | 33.8% |
| **TT rank 128** | **0.38M** | **0.685** | **4.35%** |
| PCA, 16 columns | 1.57M | 0.279 | 17.0% |
| **TT rank 256** | **1.28M** | **0.721** | **3.47%** |
| PCA, 64 columns | 6.29M | 0.603 | 5.81% |
| PCA, 128 columns | 12.58M | 0.729 | 2.99% |
| TT rank 1,024 (v4 default) | 13.24M | 0.729 | 3.01% |

**What this means.** PCA stores a full 98,304-number column for every token. The tensor train builds its 128 columns out of small shared pieces, one per zoom step, so it pays for scale structure once. At 32³ that buys about a 10× smaller basis for the same quality; at 64³ and 128³ the gap grows because PCA columns grow 8× per step and the train adds one small piece. This is the answer to "isn't it just PCA?": same family (TT-PCA), very different price.

### 6.3 De-risk test A, 21 Nov: projection in token space

Real route + the level's own detail, 128 numbers, 100 test levels.

| Quantity | Value |
|---|---|
| A solution exists (every route cell decodes right) | 99% |
| Levels with zero carving after projection | 100% |
| Open blocks changed in total | **27.7%** (carving alone: **3.1%**) |
| Open space rewritten away from the route ("ripple") | **42.9%** |
| Open-space IoU with the real level | 0.647 (carving: 0.748) |
| Solve time | about 0.3 s per level (OSQP, CPU) |

The same holds at every token count and with random detail under the route (open blocks changed, carving alone against projection):

| Tokens | Own detail: carve / projection | Random detail: carve / projection |
|---|---|---|
| 128 | 3.1% / 27.7% | 9.9% / 43.4% |
| 256 | 0.93% / 15.3% | 8.6% / 25.6% |
| 1,024 | 0.07% / 3.6% | 8.6% / 13.1% |

Projection never beats carving. A side finding: with 256 tokens a level's own detail needs only 0.93% carving and 25% of levels decode playable as they are (80% at 1,024 tokens), so E2 tests 256 tokens for the transformer too.

**Decision.** Every token touches every block, so moving tokens to fix about 60 route cells rewrites the whole level. Carving is local and changes 9× less. Projection becomes a one-paragraph negative result with this table; best-of-N and self-training take its place.

### 6.4 De-risk test C, 21 Nov: best-of-N on the GPU

The pilot transformer (model S, 0.83M parameters) retrained on the GPU with **fixed steps**, 200 generated routes. For each route we sampled 64 detail versions in one batch and kept the best of the first N. The null applies the same selection to N random real levels' detail under the same route. Share = open blocks the guarantee changed (lower = the model did more). All 200 levels were playable after the guarantee in every row.

| N | Model share | Same-N null share | Playable before guarantee (model) | Repair rate (model) |
|---|---|---|---|---|
| 1 | **6.62%** | 9.40% | 1.0% | 9.0% |
| 4 | 5.13% | 7.88% | 1.5% | 8.0% |
| 16 | **3.87%** | 6.60% | 4.5% | 8.5% |
| 64 | **2.96%** | 5.10% | 6.5% | 8.5% |

At 3,274 steps. At 10,000 steps: N = 1 gives 6.78% (no better), but the repair rate falls from 9.0% to 5.5%, and N = 16 gives 3.61% against a null of 7.11%.

**What this means.**
- **E0 reproduces on the GPU:** 6.62% against 9.40% (pilot 6.84% / 9.81%), trained in 95 s instead of 15 min on the CPU.
- **Best-of-N works and is not just "sampling more":** the model at N = 16 (3.87%) beats the null even at N = 64 (5.10%). At N = 64 the model matches the real-pair floor (3.0%), the best our 128 tokens allow.
- **Honest limits:** the model still rarely writes a fully playable level by itself (1% to 6.5%), so the guarantee is always needed. Longer training alone did not lower the share at N = 1. Self-training is the next lever to test. One run, v1 data, no objects yet.

### 6.5 Lessons kept from v4

- **Training length:** fixed steps, never clock time (15 minutes gave 1,094 steps and a share worse than random).
- **Realism scores:** the old score ranked an all-rock level best. Every score must rank all-rock worst.

---

## 7. Will it be fast? Will it be random?

**Fast: yes in batches, measured; single levels need one engineering fix.**

| Measured 21 Nov, RTX 3060 Laptop, model S | Time |
|---|---|
| Writing the tokens, batch of 500 levels | **4.6 ms per level** (CPU pilot: 21.6 ms) |
| Decoding 128 tokens into 32,768 blocks, batch of 500 | **0.04 ms per level** |
| Writing the tokens for **one** level (batch 1, plain Python loop) | **1.28 s** |

- The batch-1 time is Python and kernel-launch overhead (about 6.6 ms per token step for a tiny model), not compute. **Fix (Section 7.0 of the spec):** capture the decoding step in a CUDA graph or `torch.compile` it, and pre-allocate the KV cache. Target: under 100 ms per level at batch 1. This is a 1 to 2 day task and has to be measured, not assumed.
- Because batch 1 is overhead-bound, **best-of-16 costs almost nothing extra** in latency: 16 versions take about as long as 1.
- Endless mode makes the next chunk while the player crosses the current one (about 8 s), so even the unoptimised 1.3 s fits; the optimised number is what goes in the paper.
- A player needs about 8 seconds to walk across a chunk, so endless mode has a large margin even at batch 1 with best-of-16.
- Rules that keep it fast: one transformer under 5M parameters (headline speed uses the 0.83M model), about 250 tokens, KV cache, decoding only the 128 used columns, best-of-N as one batch, GPU flood-fill validation, no diffusion, no search over levels.
- We always report single-level latency and batched throughput separately, on GPU and CPU.

**Random: yes.**
- Every seed gives a new route, new objects and new rooms; a temperature dial sets safe or wild.
- Best-of-N could make levels more alike, so variety, unique-route rate and the copy check are reported as curves over temperature **and over N**, before and after the guarantee.

---

## 8. Datasets

| Dataset | What | Notes |
|---|---|---|
| Procedural dungeons (generator v2) | 32³, 2 to 3 floors, stairs, 0 to 2 key/door pairs, chests, fire and poison; standalone levels and chained chunks; 64³ and 128³ versions for the scaling table | 20,000 train, 1,000 val, 1,000 test for each type |
| Dream-Cubed human chunks | `human_map_chunks/` only (about 1.72 GB, raw 32³ `.npz`), CC BY-NC 4.0, one creator, 6 maps. Start and goal picked in open space | Structure only. **Leave-one-map-out**: train on 5 maps, test on the 6th, 6 folds |
| Sanity levels | All-rock, random noise, smooth blobs | Rows in every quality table |

---

## 9. How we evaluate: four questions

| Question | Measures |
|---|---|
| **Fast** | GPU and CPU; single-level latency (median, 95th percentile) and batched throughput; ms per chunk in endless mode; the cost of best-of-N |
| **Playable** | % playable (always 100) and % before the guarantee; guarantee share **at each cascade stage**; keys in order; doors truly needed; no danger on the route; every witness walk replays |
| **Accurate** | Open-space features, 1-NNA, tile-pattern KL, seam scores; all rank all-rock worst |
| **Random** | Variety, unique-route rate, copy check; all over temperature and N |

**Baselines:**
- B1 random real detail under our route, **at the same N** (best-of-N over random real levels);
- B2 real route with its own detail (the floor);
- B3 the same transformer without a route, plus carving;
- B4 PCA tokens at equal memory and at 128 columns;
- B5 endless chunks made without the entrance;
- B6 (new) token-space projection instead of carving (the negative result).

All results use 3 seeds and cluster-bootstrap intervals. A grid A\* bot walks each level in place of a human study; this is stated as a limitation.

---

## 10. Compute

| Item | Need |
|---|---|
| Training | Model S on the RTX 3060; 3 seeds × about 8 setups; well under 10 GPU-hours (to confirm in E0) |
| Tensor-train basis | Seconds at 32³ on the GPU; 64³ and 128³ fits stream batches of 500 levels |
| Dream-Cubed | About 2 GB of disk |
| Demo game | The same laptop |
| IBM quantum | Optional; free Open Plan |

No cloud and no extra GPU. The limit is people-time.

---

## 11. The quantum link (small)

Each level's tensor train is a matrix-product state, so it maps to a quantum circuit. The simulator and noise-model table from the pilot (overlap 0.32 at bond 2, 0.49 at bond 4, 19,621 two-qubit gates at bond 16) goes in as a half-page paragraph with the sentence "We claim no quantum advantage." A hardware run on `ibm_kingston` happens only if a free day appears before 27 Dec.

---

## 12. Plan and roles (21 Nov to 10 Jan)

| Dates | Nikhil (model) | Tarun (data, testing, demo) | Gate |
|---|---|---|---|
| 21 to 24 Nov | Repo and `ugen/` port; fixed-step GPU training, seeds 0 to 2; rename model | Sanity fixtures; new open-space scores; Dream-Cubed sample loader | 24 Nov: E0 reproduces 6.84% ± 1.5 |
| 25 Nov to 1 Dec | GPU pipeline (decode, lock, best-of-N); batch-1 fix (CUDA graphs); E2 rate-distortion with 3 seeds, M = 128 and 256 | GPU flood-fill validator + `test_gpu_validator_matches_cpu`; generator v2 | 29 Nov: scores rank all-rock worst |
| 2 to 8 Dec | Self-training; object tokens; proof and witness walk | No-route and PCA baselines; A\* bot; Dream-Cubed filter and leave-one-map-out splits | 2 Dec: best-of-16 below its null; 6 Dec: steps frozen |
| 9 to 15 Dec | Endless: entrance and depth tokens, seam stitch, 100-chunk chains; E12 scaling (64³, 128³) | Keys, doors, sealing, danger checks; Dream-Cubed training runs | 9 Dec: Dream-Cubed; 15 Dec: keys and danger |
| 16 to 22 Dec | Per-link analysis; timing table (GPU and CPU) | Final 3-seed runs on both datasets | 20 Dec: endless |
| 23 to 27 Dec | Buffer; reruns; figures by script | Demo prototype (2 days); buffer | 27 Dec: experiment freeze |
| 28 Dec to 3 Jan | Method, guarantee, tokenizer, endless sections | Evaluation and results sections | Full draft |
| Mon 4 Jan | Title, abstract, metadata in EasyChair | Check anonymity | Abstract deadline |
| 5 to 10 Jan | Related work, limitations, polish | Demo video; clean-machine reproduction; anonymous code archive | Submit Sun 10 Jan |

**People-time.** About 56 person-days of experiments (including 1.5 for the batch-1 fix) plus 14 of writing, about 70 in total against about 70 available. There is no slack beyond the 23 to 27 Dec buffer, so the drop order matters.

**If a gate fails:**

| Gate | Fallback |
|---|---|
| Best-of-N (2 Dec) | Report N = 1 with the carve proof; the ladder and C1 carry the paper |
| Dream-Cubed (9 Dec) | Procedural data only; Tarun moves to endless tests and the demo |
| Keys and danger (15 Dec) | 1 key and 1 door |
| Endless (20 Dec) | Standalone levels plus a 3-chunk example |

**Drop order if behind:** (1) 128³ row of E12; (2) self-training (keep best-of-N); (3) demo polish; (4) Dream-Cubed.

---

## 13. Decisions

| Idea | Decision |
|---|---|
| Route first, one fast transformer, objects as tokens | In (unchanged) |
| Endless chunks | In, with depth control; chain proof stated as a corollary |
| Projection in token space | **Out as a method; in as a negative result** |
| Best-of-N on the GPU, self-training | **In (new)** |
| TT rank 256 default, rate-distortion against PCA | **In (new)** |
| 64³ and 128³ scaling table | **In (extended)**; 64³ generation is a stretch |
| IBM hardware run | **Optional** |
| Two transformers, WFC/octree/VQ-VAE baselines, human study, distillation | Out (unchanged) |

---

## 14. Honest odds

Our judgement, not an official rate. No verified FDG acceptance rate for 2023 to 2026 exists; the last published figure we found is 47% for the joint DiGRA/FDG 2016.

| Paper state | Estimate |
|---|---|
| v4 plan with projection failing | 35 to 50% |
| v5 core: credibility fixes, metrics, ladder, rate-distortion C1, carve proof | 45 to 55% |
| Plus best-of-N clearly below its null, and keys and danger | 50 to 58% |
| Plus Dream-Cubed leave-one-map-out and endless control | 52 to 60% |

**Why it cannot honestly be called "very high":** no human study; one sceptical reviewer can sink a paper; the human data has one creator; seven weeks over the holidays. **What moves it most:** C1 holding up with 3 seeds on both datasets (this is now the strongest single result), and best-of-N plus self-training cutting the guarantee share well below the same-N null.

**Plan B:** decision 1 March; the Late-Breaking Work and Demos deadline is 8 March. The demo game suits that track.

---

## 15. Expected reviewer questions

| Question | Answer |
|---|---|
| "Isn't the tensor train just PCA?" | It is TT-PCA, and we say so. At equal memory it keeps far more of the level; it matches PCA-128 at about 10× less memory at 32³, and at 64³ and 128³ PCA does not fit where the train does (measured). Rate-distortion curve in the paper. |
| "Carving makes anything playable." | The cascade table shows how much the model, best-of-N and self-training remove before the carve, against a random-detail null at the same N. The carve is local (it writes only route, head-room and floor cells) and proved always enough; projection was tried and rewrites the level. |
| "Best-of-N is just rejection sampling." | Yes, and the null at the same N shows how much of the gain comes from the model rather than from sampling more. |
| "Why learn when a rule generator exists?" | Dream-Cubed has no rule generator; endless chunks read their entrance and depth. |
| "Endless worlds are old news." | Rule-based ones are, and 2D Mario segments with repair exist. Ours are learned, 3D, controllable by depth, and carry a playability proof. |
| "No player judged the levels." | A\* bot, open-space scores, the demo video; stated as a limitation. |
| "Is this an LLM paper?" | No: a 0.83M-parameter transformer over level tokens, "not a language model". |
| "Quantum is a buzzword." | The quantum link is one measured paragraph; "no quantum advantage". |
| "One creator in the human data." | Leave-one-map-out over 6 maps, with per-map spread. |

---

## 16. Key related work

| Work | Why it matters | Link |
|---|---|---|
| TT-PCA (Wang, Aggarwal, Aeron 2019) | Ancestor of our basis | https://arxiv.org/abs/1803.05026 |
| Zhang et al. 2020 | Learned 2D levels + MILP repair, repair cost reported | https://arxiv.org/abs/2010.06627 |
| Sturgeon-MKIII (Cooper 2023) | Level + playthrough witness; keys and doors | https://www.pcgworkshop.com/archive/cooper2023sturgeon.pdf |
| Torrado et al. 2019 | Bootstrapping a generator on its own playable output (our self-training precedent) | https://arxiv.org/abs/1910.01603 |
| Constrained adversarial networks (Di Liello et al. 2020); semantic loss | Learned playability constraints through surrogates | https://arxiv.org/abs/2007.13197 |
| HDPCG (FDG 2026) | 3D: plan, ground, validate (planners, no learning) | https://arxiv.org/abs/2602.18943 |
| Li 2026 (PCG workshop at FDG 2026) | 32³ Minecraft VQ-VAE + transformer; regime map of learnable constraints | https://www.pcgworkshop.com/archive/li2026learnable.pdf |
| Scaffold Diffusion (NeurIPS 2025) | Discrete diffusion for sparse 3D voxel structures (3D-Craft) | https://arxiv.org/abs/2509.00062 |
| Dream-Cubed (2026) | Endless learned Minecraft worlds, no playability; our human data | https://arxiv.org/abs/2604.22847 |
| DreamCraft (FDG 2024) | 3D Minecraft structures, functional constraints | https://arxiv.org/abs/2404.15538 |
| Withington et al. (FDG 2024) | What level-generation reviewers expect | https://arxiv.org/abs/2404.18657 |
| MarioGPT | Path-aware 2D generation, about 88% playable | https://arxiv.org/abs/2302.05981 |
| Shu et al. 2021 (EDRL) | Endless Mario from segments with repair | https://arxiv.org/abs/2106.15877 |
| Mawhorter and Mateas 2010 | Chunk-based generation; names a playability guarantee as an open goal | https://www.cs.hmc.edu/~pmawhorter/research/papers/procedural_level_generation_using_occupancy_regulated_extension-Mawhorter_Mateas-2010.pdf |
| Jiang, Earle et al. 2022 | Controllable 3D level generators | https://arxiv.org/abs/2206.13623 |
| Latorre 2005 | Qubit-style image encoding; entanglement across scales | https://arxiv.org/abs/quant-ph/0510031 |
| Entanglement across scales (2025) | Quantics tensor trains measure entanglement between length scales (our per-link analysis) | https://arxiv.org/abs/2507.19069 |
| PuTT (ICML 2024) | Quantics tensor trains for visual data | https://arxiv.org/abs/2406.04332 |
| Wootton (FDG 2020); Wootton et al. 2025 | Quantum PCG; quantum reservoir level generation | https://www.pcgworkshop.com/archive/wootton2020procedural.pdf, https://arxiv.org/abs/2505.13287 |
| Bultrini and Wootton (CoG 2025) | Quantum PCG roadmap and open problems | https://arxiv.org/abs/2508.09683 |
| HardNet; hard linear constraints in generative models (2025) | Projection onto constraints (our negative result's context) | https://arxiv.org/abs/2410.10807, https://arxiv.org/abs/2502.05416 |
| World-GAN | Tile-pattern KL metric | https://arxiv.org/abs/2106.10155 |
| FDG 2027 author information | Format, tracks, deadlines | http://fdg2027.org/authorinformation.html |

---

## 17. Glossary (new terms only; v4 glossary still applies)

| Term | Meaning |
|---|---|
| Rate-distortion curve | Quality against numbers stored; the fair way to compare two bases |
| Best-of-N | Write N versions of the detail for the same route, keep the one with the fewest broken route cells |
| Same-N null | The same selection applied to N random real levels' detail; the honest baseline for best-of-N |
| Self-training | Fine-tuning on the model's own best levels |
| Cascade share | Guarantee share measured after each stage (model, best-of-N, self-training, carve) |
| Leave-one-map-out | Train on 5 Dream-Cubed maps, test on the 6th |
| Depth token | Tells the model how deep in the endless dungeon a chunk is; used for difficulty |

---

## 18. The whole idea in three lines

1. **Small and fast:** a tensor-train basis 10× smaller than PCA for the same quality, and one small transformer that writes 32³ dungeons at about 5 ms each in batches on a laptop GPU.
2. **Unbreakable and endless:** route first, the best of N versions kept, a local carve with a proof, a witness walk, and chunks that chain forever and get harder with depth.
3. **Honest:** we show who built each dungeon, model, selection or guarantee, against baselines that get the same help.
