# Final results (23 Nov 2026)

Paper-facing numbers only. Every row points to the section of `results/summary.md` (the lab notebook) that has the run
folders and details. Guarantee share = cells the guarantee changed / open cells (lower is better). Null = random real
detail under the same rule. Unless stated: final model E3l, connect cleanup, 128 detail tokens, best of N by real
guarantee share, 3 seeds x 100 routes = 300 paired routes, paired Wilcoxon. Hardware: RTX 3060 Laptop (6 GB).

## 1. Playability guarantee
| Measure | Result | Source |
|---|---|---|
| Fuzz: random grids, routes and objects through the guarantee | 100,000 cases, 0 failures; rerun after the chest and door fixes: 20,000 cases, 0 failures | E7; Door fix section |
| Generated levels playable and checker-verified | 300 / 300 (every row of every experiment) | E8 and all E3-E6 runs |
| Keys collected in order | 100% | E8 |
| Doors necessary (after sealing; unfixable doors dropped with their key) | 278 / 278; 11 of 289 pairs dropped | Door fix section |
| Chests reachable | 471 / 471 | Door fix section |

## 2. Generation quality against baselines
**E6, best of N (after self-training):**
| N | Model | Null | p |
|---|---|---|---|
| 1 | **17.2%** | 27.6% | 2e-13 |
| 4 | **11.6%** | 14.1% | 3e-8 |
| 16 | **9.2%** | 9.9% | 5e-5 |
| 64 | 7.8% | 8.1% | 0.06 (n.s.) |
- Sample equivalence (log-linear interpolation of the null between N = 1, 4, 16, 64): one model sample is worth 2.9 null
  samples at N=1, 2.3 at N=4, 1.7 at N=16, 1.2 at N=64 (extrapolated). Before self-training: 1.8, 1.0, 0.7, 0.5.
- **Fresh routes (E3m, route seeds never used when 128 tokens was chosen):** N=1 18.3% vs 28.2% (p = 1.5e-12), N=16
  9.2% vs 10.2% (p = 1.1e-8); every seed significant on its own.

**E5, who-built ladder (same 300 real test routes and objects for every row):**
| Condition | N=1 | N=16 |
|---|---|---|
| Real pair (the level's own detail, upper reference) | 16.9% | n/a |
| **Ours, self-trained** | **21.1%** | **11.1%** |
| Ours, before self-training | 26.9% | 13.2% |
| Random real detail | 30.5% | 12.6% |
| PCA tokenizer, 128 columns, same model and recipe (not self-trained) | 26.1% | 13.5% |
| No-route transformer (not self-trained) | 42.7% | 14.9% |
- Ours (self-trained) beats every baseline row at N=16 with p < 1e-13. At equal recipe (before self-training), ours and
  the PCA tokenizer tie at N=1 (26.9% vs 26.1%) and are close at N=16 (13.2% vs 13.5%): do not claim TT tokens generate
  better than PCA tokens. Writing the route first matters: no-route is far worse at N=1.

**Training (E4, no self-training):** at N=1 the model passes the null at about 2,000 steps (8,000 steps: 24.4% vs 29.6%).
At N=16 it never catches the null without self-training (11.7% vs 10.3%); self-training is what wins N=16.

**Plain mode (no cleanup):** wins only at 512 tokens (E3i after self-training: N=1 10.6% vs 12.1%, p = 2.7e-5; N=16
6.4% vs 7.2%, p = 8.6e-10). At 128 tokens it loses at N=1 (13.6% vs 11.7%) and ties at N=16. Secondary result.

## 3. Novelty and realism (E6 variety, 300 levels per row)
| Measure | Ours | Reference |
|---|---|---|
| Copies of a training level (IoU >= 0.95 over shifts of up to 2) | 0% | held-out real levels: nearest-training IoU median 0.30 (ours 0.29-0.34) |
| Unique routes | 100% | |
| Variety (mean pairwise air Jaccard distance) | 0.91-0.95 | real 0.95 |
| 1-NNA against real test levels (0.5 = indistinguishable) | 0.59-0.63 | real vs real 0.49 |
| Tile-pattern KL (TPKL) against real | 0.40-0.43 | random real detail 0.25 |
- Metric sanity (all-rock must score worst): 1-NNA and TPKL pass; feature gap fails, so it is not used.

## 4. Tokens: compression and scaling
| Measure | TT | PCA | Source |
|---|---|---|---|
| 32³, numbers stored for open-space IoU 0.83 / lock share 7.7% | 5.25M (R=512) | PCA 64 columns: 6.29M numbers gives only IoU 0.40, 22% | E2 |
| Same quality at equal columns | 128 cols: IoU 0.57 | 0.57 | E2 |
| Numbers needed for equal quality | 1x | 5 to 18x | E2 |
| 128³ basis | 9.4M numbers, IoU 0.51, 81 s fit, 0.8 GB GPU | best PCA: 1.6 billion numbers, IoU 0.42, 35 min, 12.4 GB (over the 6 GB GPU) | E12 |
- TT basis size grows 5.2M -> 9.4M from 32³ to 128³; PCA grows with D³.
- E10: dungeons are much more compressible than noise at the middle bonds (rank for 99% energy at bond 4: 450 vs 2,907).
  "Early bonds hold the layout" is only partly supported: detail sits at the middle-to-fine bonds.

## 5. Speed (E11, final model, 500 levels per row, cool GPU)
| Setting | Median | p95 |
|---|---|---|
| One dungeon, N=1, all stages | 82 ms | 125 ms |
| Best of 16 by real share (12 CPU workers) | 136 ms | 258 ms |
| Batch of 500 (tokens) | 511 dungeons/s | |
| CPU only, 2 threads, N=1 / best of 16 | 730 ms / 1.27 s | 890 ms / 1.33 s |
- Measured before the chest and door fixes; the fixes add a few checks to the guarantee (not re-timed).

## 6. Endless mode (E9, model trained on chunks cut from long dungeons)
| Measure | Ours (FACE, DEPTH, entrance in the prefix) | B5 (entrance added afterwards) |
|---|---|---|
| 100-chunk chains replaying end to end | 20 / 20 | 20 / 20 |
| Seam TPKL vs chunk interior (real cut seams 0.035; two unrelated chunks glued 0.044) | **0.048** (lower on 20/20 chains, p = 2e-6) | 0.072 |
| Guarantee share | 12.1% | 12.1% |
| Exit written by the model on an allowed face | 95% | 0.1% |
| ms per chunk (median; GPU ran hot) | 153 | 155 |
- Depth control (400 chunks, same entrances for each depth bin): height changes rho +0.42, hazards +0.48, key-door
  pairs +0.40 (all p < 1e-15; shuffled-depth null |rho| 0.04). Route length is not controlled (rho +0.01; data +0.53).
- The seam metric separates real from glued seams only weakly (0.035 vs 0.044); always report it with that reference.

## 7. Not shown / limitations to state
- No human study. No real human-built data yet (Dream-Cubed pending): all training data is procedural.
- TT tokens do not generate better than PCA tokens at equal columns; their advantage is size and scaling.
- Plain mode needs 512 tokens; the deployed pipeline (connect) uses 128.
- The best-of-N advantage shrinks with N and is not significant at N=64.
