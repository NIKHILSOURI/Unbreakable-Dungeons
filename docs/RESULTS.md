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

## 7. Not shown / limitations to state
- No human study. No real human-built data yet (Dream-Cubed pending): all training data is procedural.
- TT tokens do not generate better than PCA tokens at equal columns; their advantage is size and scaling.
- Plain mode (no cleanup) does not beat the null; the claims are for the connect pipeline.
- The best-of-N advantage shrinks with N: clear at N <= 4, small at N=16 (significant pooled; per seed only on fresh
  routes), gone at N=64.
- About 38% of the hazard zones the model writes have no reachable floor and are dropped by the guarantee.
