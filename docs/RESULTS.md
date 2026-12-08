# Final results (23 Nov 2026, guarantee with the dead-space fix)

Paper-facing numbers only, all from runs with the final guarantee (every floor cell reachable). The generated source is
`results/final_tables.md` (`scripts/collect_results.py`); details and run folders are in `results/summary.md`.
Guarantee share = cells the guarantee changed / open cells (lower is better). Null = random real detail under the same
rule. Unless stated: final model E3l, connect cleanup, 128 detail tokens, best of N by real guarantee share, 3 seeds x
100 routes = 300 paired routes, paired Wilcoxon. Hardware: RTX 3060 Laptop (6 GB).

## 1. Playability guarantee
| Measure | Result | Source |
|---|---|---|
| Fuzz: random grids, routes and objects through the guarantee | 100,000 cases, 0 failures | E7 |
| Generated levels playable and checker-verified | 100% in every experiment | all runs |
| Floor reachable from the start | 100% (was 79% before the fix; real levels 99%) | E3l, E3n, E6 |
| Separate open regions per level | 1.0 (was 2.2; real levels 1.0) | E3l, E3n, E6 |
| Keys collected in order | 100% | E8 |
| Doors necessary (unfixable doors dropped with their key) | 278 / 278; 11 of 289 pairs dropped | E8 |
| Chests reachable | 471 / 471 | E8 |
| Hazard zones kept (zones over no reachable floor are dropped) | 354 of the model's 574 | E8 |
| Real test levels through the guarantee | 0.4% of cells changed on average | test_guarantee_v2 |

## 2. Generation quality against random real detail (connect)
| Condition | N=1 model / null (p) | N=16 model / null (p) |
|---|---|---|
| E3l, original routes | **21.1% / 31.0%** (1e-10) | **10.6% / 11.0%** (0.04; per seed 0.79, 0.13, 0.06) |
| E3n, fresh routes (never used to choose 128 tokens) | **21.3% / 31.3%** (4e-10) | **10.3% / 11.2%** (2e-6; every seed p < 0.03) |

**E6, best of N (after self-training):**
| N | Model | Null | p |
|---|---|---|---|
| 1 | **20.0%** | 32.3% | 9e-12 |
| 4 | **13.3%** | 15.7% | 8e-8 |
| 16 | **10.4%** | 10.9% | 3e-3 |
| 64 | 8.8% | 8.8% | 0.62 (tie) |
- Sample equivalence (log-linear interpolation of the null between N = 1, 4, 16, 64): one model sample is worth 2.8 null
  samples at N=1, 2.0 at N=4, 1.4 at N=16, 1.0 at N=64. Before self-training: 1.6, 1.0, 0.6, 0.4.
- Before self-training the model wins only at N=1 (27.0% vs 33.0%) and loses at N >= 16 (13.0% vs 11.5% at N=16).

**E5, who-built ladder (same 300 real test routes and objects for every row):**
| Condition | N=1 | N=16 |
|---|---|---|
| Real pair (the level's own detail, upper reference) | 17.1% | n/a |
| **Ours, self-trained** | **21.4%** | **11.3%** |
| Ours, before self-training | 27.4% | 13.4% |
| Random real detail | 32.2% | 12.9% |
| PCA tokenizer, 128 columns, same model and recipe (not self-trained) | 26.5% | 13.7% |
| No-route transformer (not self-trained) | 46.3% | 15.5% |
- Ours (self-trained) beats every baseline row at N=16 with p < 1e-14. At equal recipe (before self-training) ours and the
  PCA tokenizer are close (N=1 27.4% vs 26.5%; N=16 13.4% vs 13.7%): do not claim TT tokens generate better than PCA
  tokens. Writing the route first matters: no-route is far worse at N=1.

**Training (E4, no self-training):** at N=1 the model passes the null at about 3,000 steps (8,000 steps: 27.9% vs 32.3%).
At N=16 it never catches the null without self-training (12.9% vs 11.5%).

**Plain mode (no cleanup) loses** with the final guarantee: 512 tokens (E3i) N=1 26.8% vs 24.2%, N=16 13.6% vs 10.1%
(p = 9e-32); 128 tokens N=1 20.5% vs 23.2% (p = 0.07), N=16 10.1% vs 9.7%. Plain-mode levels leave the most sealed-off
space, which the guarantee now has to join or fill. Connect is the pipeline; plain mode is not a claim.

## 3. Novelty and realism (E6 variety, 300 levels per row)
| Measure | Ours (after self-training, N = 1 to 64) | Reference |
|---|---|---|
| Copies of a training level (IoU >= 0.95 over shifts of up to 2) | 0% | held-out real: nearest-training IoU median 0.30 (ours 0.31-0.34) |
| Variety (mean pairwise air Jaccard distance) | 0.90-0.94 | real 0.945 |
| 1-NNA against real test levels (0.5 = indistinguishable) | 0.59-0.64 | real vs real 0.49 |
| Tile-pattern KL (TPKL) against real | 0.38-0.42 | random real detail 0.24 |
- Metric sanity (all-rock must score worst): 1-NNA and TPKL pass; feature gap fails, so it is not used.

## 4. Tokens: compression and scaling (E2, E12, E10)
| Measure | TT | PCA |
|---|---|---|
| 32³, R=512, 512 columns | 5.25M numbers, IoU 0.83, lock share 9.0% | 256 columns: 25.2M numbers, IoU 0.71, 13.5%; 64 columns: 6.29M, IoU 0.40, 24.4% |
| Equal columns (128) | IoU 0.57 | IoU 0.57 |
| Numbers needed for equal quality | 1x | 5 to 18x |
| 128³ basis (E12) | 9.4M numbers, IoU 0.51, 81 s fit, 0.8 GB GPU | best PCA: 1.6 billion numbers, IoU 0.42, 35 min, 12.4 GB (over the 6 GB GPU) |
- E10: dungeons are much more compressible than noise at the middle bonds (rank for 99% energy at bond 4: 450 vs 2,907).
  "Early bonds hold the layout" is only partly supported: detail sits at the middle-to-fine bonds.

## 5. Speed (E11, final model, 500 levels per row, all checker-verified)
| Setting | Median | p95 |
|---|---|---|
| One dungeon, N=1, all stages | 110 ms | 202 ms |
| Best of 16 by real share (12 CPU workers) | 237 ms | 480 ms |
| Batch of 500 (tokens) | 473 dungeons/s | |
| CPU only, 2 threads, N=1 / best of 16 | 1.08 s / 1.91 s | 1.37 s / 2.14 s |
- The dead-space step costs most of the difference from the earlier 82 ms / 136 ms. The laptop GPU ran hot during the
  day; absolute times vary by up to 2x with temperature.

## 5b. Timing protocol (E15, 29 Nov, cool GPU, every stage separately)
`scripts/e15_timing.py`, run `results/e15_timing/20261129-044125`. Each row started at 46-58 C; 500 levels x 3 repeats
(GPU, chunk), 100 x 3 (CPU); median / p95 ms; checker ok 100% in every row.
| Setting | TT | PCA |
|---|---|---|
| GPU, N=1: tokens / decode / guarantee / total | 70.8 / 1.5 / 26.4 / **99.1** (p95 169) | 70.8 / 0.9 / 23.1 / **95.1** (p95 166) |
| GPU, best of 16 (12 CPU workers): tokens / decode / guarantee / total | 99.2 / 1.8 / 94.4 / **195.1** (p95 353) | 99.0 / 1.2 / 80.5 / **181.4** (p95 350) |
| GPU, batch of 500 (tokens only) | 545 levels/s | 548 levels/s |
| CPU 2 threads, N=1 / best of 16, total | 0.72 s / 1.35 s | 0.70 s / 1.26 s |
| Endless chunk, best of 16 (TT chunk model) | **204.5** (p95 353) | n/a |
| Basis | 5.25M numbers, 20.0 MB | 12.58M numbers, 48.0 MB |
| Peak GPU memory, N=1 / N=16 / batch 500 | 255 MB / 369 MB / 3.78 GB | 111 MB / 174 MB / 1.90 GB |
- Guarantee steps, median (p95) ms per candidate, TT N=1: dead space 10.2 (49), seal 2.4 (40), witness 2.2, cleanup 1.7,
  hazard drop 1.2, objects 1.1, door drop 1.1, chest re-check 0.8, route 0.6, repair 0.5, checker 0.1, lock < 0.1.
- Token sampling dominates; the two tokenizers take the same time. These replace the warm-GPU E11 numbers in section 5.

## 6. Endless mode (E9, model trained on chunks cut from long dungeons)
| Measure | Ours (FACE, DEPTH, entrance in the prefix) | B5 (entrance added afterwards) |
|---|---|---|
| 100-chunk chains replaying end to end | 20 / 20 | 20 / 20 |
| Guarantee share | **14.9%** (lower on paired chains, p = 2e-6) | 19.1% |
| Seam TPKL vs chunk interior (real cut seams 0.035; two unrelated chunks glued 0.044) | **0.042** (lower on 20/20 chains, p = 2e-6) | 0.077 |
| Exit written by the model on an allowed face | 95% | 0% |
| ms per chunk (median, hot GPU) | 272 | 255 |
- Depth control (400 chunks, same entrances for each depth bin): height changes rho +0.42 (6.3 -> 14.6 by bin),
  key-door pairs +0.40 (0.28 -> 1.00), hazards written by the model +0.48 (0.57 -> 2.23; +0.30 after zones with no
  floor are dropped), all p < 1e-8; shuffled-depth null |rho| 0.04. Route length is not controlled (rho +0.01).
- The seam metric separates real from glued seams only weakly (0.035 vs 0.044); report it with that reference.

## 6b. Real-time endless PC demo (E18, tasks 5 and 6, 29 Nov)
`demo/server.py` (endless model of section 6, best of 16, full guarantee, 3 chunks generated ahead of the player) and
`demo/endless_fps.html` (three.js first-person view, auto walk along each chunk's witness walk). Measured in a separate
Chrome window (fresh profile, background throttling off) on the RTX 3060 Laptop GPU; report `demo/e18_report.py`.
| Measure | 30-minute walk (`results/e18_demo/20261129-163100`) | Video run with walk-back (`20261129-170458`) |
|---|---|---|
| Chunks walked | 132 (4.3 per minute) | 14 forward, then back 7 and forward again |
| Stalls (player waits for a chunk) | **0** | **0** |
| Frame rate, median / minimum | 165 / 139 fps (1583 x 905, the screen's refresh limit) | 165 / 154 fps (1920 x 1080) |
| Chunk generation on the server, median / p95 | 472 / 643 ms | 461 / 975 ms |
| Request to mesh in the browser, median / p95 | 497 / 672 ms | 431 / 627 ms |
| Playable and checker-verified chunks | 100% (137 chunks) | 100% |
| Stored chunk (tokens + route + objects + guarantee diff, zlib), median | **310 bytes** | 294 bytes |
| Same blob with the final voxels instead of tokens + diff | 465 bytes | 450 bytes |
| Raw voxels | 32,768 bytes | 32,768 bytes |
| Chunk rebuilt from disk exactly | 100% | 100% |
| Rebuild from disk (decode + diff), median | n/a | 17 ms (10 chunks; 78 ms with the HTTP round trip) |
- Generation is slower than in E9 (472 vs 272 ms) because the GPU also renders at 165 fps; 3 chunks ahead covers it
  with a wide margin (a chunk is walked in about 14 s).
- Tokens + diff are 1.5x smaller than compressed voxels and 105x smaller than raw voxels; the diff is the guarantee's
  changes (about 14% of open cells), so the gain is modest. Claim it as exact and compact, not as a big compression win.
- Video: `results/e18_demo/20261129-170458/demo_e18.mp4` (160 s, 1080p60, canvas only so nothing identifying, not in
  git): walk with HUD, keys and a chest collected, depth colours changing, walk back with chunks rebuilt from disk.

- Generation video (main demo video): `results/gen_video/20261129-181837/generation_video.mp4` (84 s, 1080p60, not in
  git) shows one real run of the final model on synthetic dungeons (seed 2, candidate 11 of 16): 24 route tokens, 5
  objects, the model's own detail tokens decoded after each token, best of 16 (shares 9.5% to 48.8%), the guarantee
  (109 cells carved, 5 filled, 9.5% of open space), the finished dungeon and the checker's 34-step walk. Dream-Cubed is
  validation only (7c) and is not shown in any video.

## 7a. TT version vs the version without TT (PCA tokens), both self-trained (task 1, 29 Nov)
Same transformer, format, quantiser rule, guarantee, best of N and self-training recipe; PCA = 128 dense PCA columns (E5
B4 models, self-trained like E3l). Null = random real TT detail (all 512 tokens) for both. 3 seeds x 100 routes, connect,
128 detail tokens; each version writes its own routes, so the comparison is through each one's paired null.
| Condition | TT model / null (p) | PCA model / null (p) |
|---|---|---|
| E3l routes, N=1 | 21.1% / 31.0% (1e-10) | 19.9% / 33.5% (9e-11) |
| E3l routes, N=16 | 10.6% / 11.0% (0.04) | 11.2% / 10.9% (0.59, tie) |
| Fresh routes (E3n), N=1 | 21.3% / 31.3% (4e-10) | 21.1% / 29.9% (3e-10) |
| Fresh routes (E3n), N=16 | 10.3% / 11.2% (2e-6) | 11.6% / 10.8% (null better, 0.04) |
| E6 N = 1 / 4 / 16 / 64 | 20.0 / 13.3 / 10.4 / 8.8% vs null 32.3 / 15.7 / 10.9 / 8.8% | 19.8 / 13.8 / 11.3 / 9.8% vs null 29.9 / 15.4 / 11.1 / 9.0% |
| E6 p (model vs null) | 9e-12, 8e-8, 3e-3, 0.62 | 1e-9, 6e-4, 0.29, 7e-6 (null better) |
| Variety: copies, variety, 1-NNA, TPKL (N = 1 to 64) | 0%, 0.90-0.94, 0.59-0.64, 0.38-0.42 | 0%, 0.92-0.94, 0.60-0.64, 0.36-0.40 |
| Basis size | 5.25M numbers (512 columns) | 12.58M numbers (128 columns) |
- Playable and checker-verified: 100% in every row for both versions.
- Tie at N <= 4. At N >= 16 TT keeps a small edge over the null that PCA does not; small, so the claim stays: equal
  quality, TT smaller (E2) and scalable (E12). GPU memory and time per stage: section 5b (E15).

## 7b. Environments (E16, task 3, 29 Nov): caves and towers
Same pipeline, guarantee and checker (unchanged); one model per environment with the E3d + E3l recipe and its own TT
basis; null = random real detail of that environment. 3 seeds x 100 routes, connect, 128 tokens; means with medians
(cave shares are heavy-tailed).
| Environment | N=1 model / null (p) | N=16 model / null (p) | Real levels through the guarantee |
|---|---|---|---|
| Dungeons (E3l) | 21.1% / 31.0% (1e-10) | 10.6% / 11.0% (0.04) | 0.41% |
| Caves | **22.8% / 55.1%**, median 6.1 / 8.9% (2e-10) | 4.4% / 3.3%, median 2.9 / 3.1% (0.49, tie) | 2.18% |
| Towers | **9.5% / 38.3%**, median 2.9 / 29.5% (8e-36) | **3.9% / 4.6%**, median 1.9 / 3.6% (3e-14) | 1.87% |
| Measure | Dungeons | Caves | Towers |
|---|---|---|---|
| Playable, checker-verified, floor reachable | 100% | 100% | 100% |
| Air IoU at 128 TT tokens: dungeon basis / own basis | 0.58 | 0.19 / 0.59 | 0.39 / 0.93 |
| 1-NNA (model N=16 / null N=16 / held-out real) | 0.59-0.64 / n/a / 0.49 | 0.59 / 0.63 / 0.53 | 0.58 / 0.58 / 0.51 |
| TPKL (model N=16 / null N=16) | 0.38-0.42 / 0.24 | 0.17 / 0.08 | 0.16 / 0.06 |
| Copies of a training level, model N=16 | 0% | 0% | 2.3% (7 of 300) |
| GPU N=1 / best of 16 total, median ms (E15 protocol) | 99 / 195 | 88 / 152 | 127 / 271 |
- The dungeon basis does not transfer (caves IoU 0.19); each environment gets its own basis (13 s fit, 5.25M numbers).
- Claim: the pipeline works unchanged on two more environments; the model beats random real detail at N=1 in both and
  at N=16 in towers. Caves at N=16 is a tie. Towers show a few near-copies (simple stacked floors).

## 7c. Real human-built levels (E17, Dream-Cubed, task 4, 29 Nov)
Data: Dream-Cubed `human_map_chunks` (6 human-built Minecraft maps, CC BY-NC 4.0, see `data/LICENSES.md`), mapped by
block name to AIR / SOLID / STAIR (`ugen/dreamcubed.py`), objects placed by `generator_v2.place_objects` on each chunk's
own walkable floor. 1,357 to 1,443 usable chunks per map (of 1,500 tried); leave-one-map-out, 6 folds (about 6,950
training levels from 5 maps, 1,000 test levels from the sixth). Per fold one TT model (own basis) and one PCA model
(own 128-column basis), E3d + E3l recipe, seed 0, 100 routes per fold, connect, 128 tokens. Null = random real TT detail
of the training maps. Pooled = 6 folds x 100 routes = 600 pairs. Shares are heavy-tailed (chunks are 66-75% air and some
random real detail decodes to near-solid rock, which makes the guarantee dig more cells than the level has open cells),
so medians and per-route wins are the main numbers; means are given for completeness.
| Pooled over 6 folds (600 routes) | TT model / null | PCA model / null |
|---|---|---|
| N=1 median share | **0.61% / 19.2%** | **0.06% / 18.7%** |
| N=1 mean share (p) | 1.66 / 86.0 (1e-44) | 1.43 / 71.6 (2e-55) |
| N=1 routes where the model needs less repair | 77-83% per fold | 79-85% per fold |
| N=16 median share | **0.00% / 0.15%** | **0.00% / 0.15%** |
| N=16 mean share | 1.17% / 0.76% | 1.80% / 0.72% |
| N=16 routes: model better / null better / tie (p) | **68% / 21% / 11%** (4e-15) | **62% / 25% / 14%** (3e-7) |
| Playable and checker-verified | 100% | 100% |
- Per fold at N=16 (TT, model better / null better): ancient_empire 67/21, kingdom_of_sarano 57/26, marethea 72/18,
  osirion 70/20, sora_kingdom 71/19, the_5_bridges 71/19. PCA: 66/19, 58/27, 61/28, 58/23, 60/26, 67/24.
- The mean at N=16 favours the null: on about 8% of routes the model's best candidate still needs more than 5% of the
  open cells changed (null 3%). Claim the median and per-route result, and state the tail.
| Measure (per fold, range over the 6 folds) | TT | PCA | Real held-out |
|---|---|---|---|
| 1-NNA vs 300 real held-out levels, N=16 | 0.48-0.70 | 0.44-0.70 | 0.47-0.54 |
| TPKL, N=16 | 0.11-0.21 | 0.11-0.20 | n/a |
| Variety, N=16 | 0.27-0.32 | 0.26-0.34 | n/a |
| Near-copies of a training level (air IoU >= 0.95), N=16 | 38-89% | 44-89% | 29-32% (folds 0, 4) |
| Real levels through the guarantee: share | n/a | n/a | 0.38-1.44% |
| Air IoU at 128 TT tokens: dungeon basis / own basis | 0.26-0.28 / 0.91-0.94 | | |
- Near-copy rate is high even for real held-out chunks (about 30%): neighbouring chunks overlap (stride 8) and many are
  mostly sky over a flat floor. Generated levels are near-copies more often than real held-out ones, so the model leans
  to common open shapes on this data. State this as a limitation; do not claim novelty on Dream-Cubed.
- Rate-distortion (E2, fold 0): at 128 columns TT reaches air IoU 0.931 with 0.38M numbers (R=128) where PCA needs
  12.58M numbers (IoU 0.930), 33x smaller; TT R=512 (the pipeline basis) 4.66M numbers, IoU 0.931.
- Timing (E15 protocol, fold-0 models, cool GPU), GPU N=1 / best of 16, median ms: TT 131 / 428, PCA 112 / 345; batch of
  500: 543 / 548 levels/s. Best of 16 is slower than on dungeons (195 ms) because the guarantee runs longer on large
  open chunks (pool 326 ms TT). Peak GPU memory in training: TT 4.0 GB, PCA 1.9 GB.
- Claim: the unchanged pipeline makes 100% playable levels on real human-built data, and the model beats random real
  detail on most routes at N=1 and N=16 for both tokenizers (leave-one-map-out, so test maps are unseen). TT and PCA tie
  in quality; TT stays much smaller.

## 7. Not shown / limitations to state
- No human study. Real human-built data (Dream-Cubed, 7c) is structure from Minecraft maps with procedurally placed
  objects; the other training data is procedural.
- The version without TT is the PCA tokenizer; there is no VQ-VAE tokenizer comparison. The full pipeline runs at 32³
  only (E12 scales the tokenizer, not generation).
- TT tokens do not generate better than PCA tokens at equal columns; their advantage is size and scaling.
- Plain mode (no cleanup) does not beat the null; the claims are for the connect pipeline.
- The best-of-N advantage shrinks with N: clear at N <= 4, small at N=16 (significant pooled; per seed only on fresh
  routes), gone at N=64.
- About 38% of the hazard zones the model writes have no reachable floor and are dropped by the guarantee.
- Dream-Cubed (7c): the model's N=16 mean share is above the null's (a tail of hard routes), and generated chunks are
  near-copies of training chunks more often than real held-out chunks are.

## Paired baseline pilots on bundled dungeons

The CPU pilot used 12 fixed v2 test routes across all three bundled TT seeds. Random raw retrieval and route-matched
retrieval drew from the same 1,000-grid training library per seed. All 36 route-seed pairs replayed at both budgets
for the three methods below. These are pilot measurements.

| Method | Mean repair share, N=1 | Mean repair share, N=16 | Mean edited voxels, N=1 / N=16 |
|---|---:|---:|---:|
| TT transformer | 19.8% | 12.1% | 159 / 134 |
| Random raw training grid | 19.0% | 10.7% | 185 / 155 |
| Route-matched training grid | 9.0% | 7.4% | 107 / 115 |

Route-matched retrieval scores the 1,000 library grids before spending its repair budget. The all-solid control
replayed on all 36 pairs with a mean of 186 final air voxels. The held-out source geometry had 0.19% mean repair
share and 1,012 mean final air voxels. Repair share uses final air volume as its denominator, so absolute edits
matter when methods yield different amounts of open space.

The WFC validation sweep used 16 v2 validation routes with one free and one route-constrained attempt per route for
each setting. All three all-solid pattern weights completed 32/32 drafts. The original weight of 1.0 gave the smallest
gap between median draft air volume and training air volume, about 1,794 voxels, and is the frozen setting.

A separate WFC pilot used four fixed test routes across three seeds at N=1. All 12 route-seed pairs replayed for each
WFC variant. Free WFC averaged 87.9% repair share, route-constrained WFC averaged 49.8%, and free single-example WFC
averaged 172.9%. Repair share can exceed 100% when the number of edited voxels exceeds the final air volume. We
checked all 24 full-training WFC drafts for learned overlaps and checked the route requirements on the constrained
drafts.

World-GAN passed CPU training and sampling smoke tests across all four scales, including resume from an interrupted
fit. The full World-GAN and Dream-Cubed comparisons need a CUDA run with the corresponding training assets. The
six-fold runner was exercised with fixture data to verify exemplar assignment, exclusion of the held-out map,
and aggregation.
