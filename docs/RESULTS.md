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
- Generation is slower than in E9 (472 vs 272 ms). The GPU also renders at 165 fps, which may explain it (not tested);
  3 chunks ahead covers it with a wide margin (a chunk is walked in about 14 s).
- Tokens + diff are 1.5x smaller than compressed voxels and 105x smaller than raw voxels; the diff is the guarantee's
  changes (about 14% of open cells), so the gain is modest. Claim it as exact and compact, not as a big compression win.
- Video: `results/e18_demo/20261129-170458/demo_e18.mp4` (160 s, 1080p60, canvas only so nothing identifying, not in
  git): walk with HUD, keys and a chest collected, depth colours changing, walk back with chunks rebuilt from disk.

- Generation video (main demo video): `results/gen_video/20261129-181837/generation_video.mp4` (84 s, 1080p60, not in
  git) shows one real run of the final model on synthetic dungeons (seed 2, candidate 11 of 16; the script skips seeds
  until a route has a key-door pair, so seed 1 was skipped): 24 route tokens, 5 objects (2 keys, 2 doors, 1 hazard, no chest), the model's own detail tokens decoded after each token, best of 16 (shares 9.5% to 48.8%), the guarantee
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
of the training maps. Pooled = 6 folds x 100 routes = 600 pairs. Shares are fractions of the FINAL open cells and are
very heavy-tailed here: chunks are 66-75% air, and the connect cleanup (prune) fills every open region the route does
not touch. When the route runs through a small pocket of a large open chunk, most of the chunk is filled and the share
goes far above 100% (checked 14 Dec on the 600 real held-out levels: 66 of 600 above 100%; worst level 26,218 of its
26,492 open cells filled, 30 dug, 304 left open, share 8,634%). So medians and per-route wins are the main numbers;
means are given for completeness and are not comparable with the dungeon shares.
| Pooled over 6 folds (600 routes) | TT model / null | PCA model / null |
|---|---|---|
| N=1 median share | **0.61% / 19.2%** | **0.06% / 18.7%** |
| N=1 mean share (p) | 166% / 8,599% (1e-44) | 143% / 7,156% (2e-55) |
| N=1 mean share per fold | 30-741% / 5,821-12,758% | 20-657% / 5,652-8,561% |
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
| Real levels through the guarantee: mean share (pooled median) | n/a | n/a | 38-144% (17.5%) |
| Air IoU at 128 TT tokens: dungeon basis / own basis | 0.26-0.28 / 0.91-0.94 | | |
- Near-copy rate is high even for real held-out chunks (about 30%), although they come from a map the model never saw.
  The cause is not checked (chunk overlap cannot explain it: overlap is within one map). Generated levels are
  near-copies more often than real held-out ones, so the model leans to common open shapes on this data. State this as
  a limitation; do not claim novelty on Dream-Cubed.
- Rate-distortion (E2, fold 0, one fit): at 128 columns a rank-128 TT basis reaches air IoU 0.931 with 0.38M numbers
  where PCA needs 12.58M (IoU 0.930). The pipeline uses TT R=512 (5.25M numbers), about 2.4x smaller than PCA; quote
  2.4x for the pipeline and 33x only for the rank-128 basis.
- Timing (E15 protocol, fold-0 models, cool GPU), GPU N=1 / best of 16, median ms: TT 131 / 428, PCA 112 / 345; batch of
  500: 543 / 548 levels/s. Best of 16 is slower than on dungeons (195 ms) because the guarantee runs longer on large
  open chunks (pool 326 ms TT). Peak GPU memory in training: TT 4.0 GB, PCA 1.9 GB.
- Claim: the unchanged pipeline makes 100% playable levels on real human-built data, and the model beats random real
  detail on most routes at N=1 and N=16 for both tokenizers (leave-one-map-out, so test maps are unseen). TT and PCA tie
  in quality; TT is smaller (2.4x for the pipeline basis). Playability here partly comes from filling large open areas
  away from the route (see above); say so.

## 7d. Published and copy baselines (E19, Tarun's frozen design, GPU run of 15 Dec)
100 held-out routes x 3 seeds, one proposal per method (not best of N), `join_attempts: 4`, full-size World-GAN.
Repair per 100 open cells of the final grid, mean (median). "On route" = edits inside the requested route cells,
"away" = all other edits; the two add up to the total. From `scripts/e19_split.py results/e19_v2/rows.csv`. Paired
Wilcoxon over 300 (seed, route) pairs; "ours better" counts pairs where ours needs less repair.

| Method | Total | On route | Away from route | Raw copies | Ours minus method (ours better / worse, p) |
|---|---|---|---|---|---|
| Real level of the route (ceiling) | 0.91 (0.00) | 0.04 | 0.87 (0.00) | 0/300 | |
| Retrieval, best route match of 1,000 | 8.55 (7.63) | 6.74 | 1.81 (0.20) | 300/300 | +16.72 (15 / 285, 7e-45) |
| Retrieval, best of 16 | 11.90 (10.24) | 9.73 | 2.18 (0.27) | 300/300 | +13.37 (41 / 259, 1e-35) |
| Random raw real level | 23.63 (14.69) | 14.43 | 9.20 (0.36) | 300/300 | +1.65 (113 / 187, 2e-5) |
| **Ours (E3l)** | 25.27 (18.04) | 14.97 | 10.30 (4.57) | 0/300 | |
| Ours before self-training | 28.19 (23.70) | 18.60 | 9.60 (5.43) | 0/300 | -2.92 (205 / 95, 1e-13) |
| Random TT detail (512) | 37.77 (24.52) | 15.94 | 21.83 (7.63) | 0/300 | -12.50 (207 / 93, 2e-14) |
| Ours with the wrong route | 38.31 (29.97) | 19.48 | 18.82 (9.57) | 0/300 | -13.03 (241 / 59, 4e-26) |
| Random TT detail (128) | 41.77 (30.89) | 18.29 | 23.48 (10.73) | 0/300 | -16.50 (239 / 61, 1e-27) |
| WFC with route pinned | 56.98 (49.63) | 0.04 | 56.94 (49.58) | 0/300 | -31.71 (267 / 33, 2e-40) |
| World-GAN (full size) | 61.95 (40.44) | 26.06 | 35.89 (21.42) | 0/300 | -36.68 (233 / 67, 3e-28) |
| Route carved in solid rock | 100.00 (100.00) | 88.02 | 11.98 (0.00) | 0/300 | |
| WFC, one example | 130.81 (76.09) | 13.72 | 117.09 (62.98) | 0/270 (30 contradictions) | -105.21 (247 / 23, 3e-40) |
| WFC | 179.44 (127.37) | 15.32 | 164.11 (112.93) | 0/300 | -154.16 (297 / 3, 5e-48) |

- We beat both published generators (WFC, World-GAN) and every non-copy control clearly.
- Every method that needs less repair than ours copies a training level before repair (300/300); ours makes 0 copies.
  Framing (decided 14 Dec): among methods that make new levels, ours needs the least repair. Report copy baselines as
  copy baselines, not hidden.
- Random raw real levels now beat ours slightly but significantly (CPU pilot: a tie, 23.28 vs 23.99). Do not claim a
  tie or a win over random raw. Our mean moved 23.28 (CPU) to 25.27 (GPU), within the seed-to-seed spread (GPU per seed
  22.1 / 25.8 / 27.9, CPU 27.5 / 20.6 / 21.7): one proposal per route is noisy. Random raw also changed slightly
  (seed 2: 19.29 CPU, 18.27 GPU; 0/300 trace hashes match); cause not checked.
- Retrieval wins mostly on route cells (6.74 vs 14.97): the best-matching stored level already has open space where the
  route goes. Away from the route, real levels are usually clean (median 0.20 to 0.36 vs ours 4.57), with a few large
  failures.
- Full-size World-GAN (61.95) is about half the reduced CPU version (123.01); WFC numbers barely change.
- The on/off split is a secondary analysis added after seeing the CPU pilot (before the GPU run); label it so in the
  paper. The same split is planned for the Dream-Cubed comparison, where the prune filling shows up as edits away from
  the route.

## 7e. Baselines on Dream-Cubed (E19 `--dataset dreamcubed`, 15 Dec, no World-GAN)
Leave-one-map-out: 6 folds ("seeds" in the rows) x 100 held-out routes, one proposal per method, same settings as 7d.
World-GAN left out (about 57 GPU hours for 30 fits). Rows stay in `data/dreamcubed_raw/e19` (never commit or share).
Repair per 100 open cells, mean (median); paired Wilcoxon over 600 (fold, route) pairs.

| Method | Total | On route | Away from route | Raw copies | Ours minus method: median (ours better / worse, p) |
|---|---|---|---|---|---|
| **Ours (E3l)** | 154.38 (1.99) | 0.58 | 153.80 (1.95) | 69/600 | |
| Ours before self-training | 89.87 (5.67) | 0.53 | 89.34 (5.62) | 75/600 | 0.00 (286 / 219, 0.01) |
| Retrieval, best of 1,000 | 57.59 (11.25) | 0.04 | 57.56 (11.20) | 600/600 | -2.08 (342 / 209, 2e-7) |
| Real level of the route | 87.69 (19.58) | 0.00 | 87.69 (19.58) | 55/600 | -9.47 (389 / 157, 2e-20) |
| Retrieval, best of 16 | 144.72 (19.77) | 0.18 | 144.54 (19.71) | 600/600 | -9.30 (399 / 180, 2e-18) |
| WFC with route pinned | 159.39 (125.34) | 0.00 | 159.39 (125.34) | 0/600 | -107.36 (558 / 42, 2e-71) |
| WFC | 346.72 (234.43) | 0.89 | 345.83 (233.27) | 0/600 | -211.39 (570 / 30, 2e-76) |
| WFC, one example | 1,725 (204.54) | 7.78 | 1,717 (202.99) | 2/451 (149 contradictions) | -181.69 (405 / 46, 6e-57) |
| Random TT detail (512) | 6,380 (18.43) | 21.11 | 6,359 (18.32) | 63/600 | -13.24 (438 / 161, 2e-32) |
| Ours with the wrong route | 6,439 (7.61) | 18.31 | 6,420 (7.50) | 73/600 | -2.27 (380 / 204, 1e-16) |
| Random raw real level | 6,913 (36.96) | 22.53 | 6,891 (36.55) | 600/600 | -26.17 (454 / 144, 8e-44) |

- Per route (the study's paired test) ours needs less repair than every other method, including retrieval (342 vs 209
  routes) and the real level of the route itself (389 vs 157). Ours has the lowest median of all methods (1.99).
- Means are dominated by a few huge fills: almost all repair is away from the route (the prune filling of open
  regions the route does not touch, see 7c). On the mean, retrieval (57.6), the real level (87.7) and ours before
  self-training (89.9) are lower than ours (154.4). Report both mean and median; do not claim a win on the mean.
- Per fold, ours: 84 / 75 / 53 / 288 / 222 / 204; retrieval: 71 / 38 / 28 / 108 / 62 / 39.
- Ours vs before self-training: median tie (0.00), slightly more routes better (286 vs 219, p = 0.01), mean worse.
- Raw copies for non-copy methods (ours 69, real level 55): exact matches to some training chunk; probably very simple
  chunks shared across maps. Cause not checked.
- The on/off split is the secondary analysis declared in 7d (added after the CPU pilot).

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
  near-copies of training chunks more often than real held-out chunks are. On large open chunks the cleanup fills most
  of the open space away from the route, so mean shares there exceed 100%.
