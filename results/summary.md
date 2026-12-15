# Results summary (every number here comes from a logged run)

## E0: pilot reproduction on the GPU (v1 data, pilot basis R=1024, M=128, model S, 3,274 fixed steps, seeds 0-2)
Run: `results/e0_pilot/20261121-163828` (200 routes per seed; N = number of detail versions; null = same selection over random real detail)

| Condition | Guarantee share (mean ± sd over seeds) | Repair rate | Final playable |
|---|---|---|---|
| model N=1 | 6.81% ± 0.10 | 7.7% | 100% |
| model N=4 | 4.86% ± 0.03 | 7.2% | 100% |
| model N=16 | 3.75% ± 0.11 | 6.8% | 100% |
| null N=1 | 9.81% ± 0.21 | 10.3% | 100% |
| null N=4 | 8.11% ± 0.22 | 8.3% | 100% |
| null N=16 | 6.78% ± 0.21 | 7.3% | 100% |

- Gate (6.84% ± 1.5 at N=1): **passed**. Pilot null 9.81%: matched exactly.
- Playable before the guarantee: 0 to 1% (the model alone almost never writes a fully walkable level).
- Routes copied from training: 0% in all seeds.
- Quality (100 levels, N=16, seed 0): open-space pockets 11.6 per level (real 1.0); reachable share of walkable floor 0.68 (real 0.99); dead-end share 0.075 (real 0.002). The cleanup pass and v2 runs target these.

## E3 (first pass): v2 dungeons with objects (basis R=256, M=256 tokens, NW=32, model M 2.78M params, 8,000 steps, seed 0)
Run: `results/e3_v2/20261121-165707` (120 routes; every level playable and accepted by the independent checker)

| Condition | Model share | Same-N null share |
|---|---|---|
| plain, N=1 | 15.5% | 14.2% |
| plain, N=16 | 10.0% | 11.4% |
| cleanup with prune, N=16 | 39.7% | 89.8% |

- At N=1 the v2 model is not better than random real detail: v2 levels (3 floors, keys, longer routes) are much harder than v1. Not yet a paper-quality result.
- Prune makes levels tidy (open-space pockets 12.5 -> 2.1, feature gap 35.4 -> 5.9) but deletes whole rooms; replaced next by "connect" (dig a corridor to the route instead).

## E3b: quality settings on the same v2 model (100 routes, best of 16; null gets the same setting)
Run: `results/e3b_quality/20261121-173132`

| Setting | Model | Null | Open pockets per level (real 1.0) | Feature gap |
|---|---|---|---|---|
| plain | 10.0% | 11.4% | 12.5 | 35.4 |
| connect rooms (corridor to route) | 18.6% | 19.2% | 2.35 | 6.6 |
| connect + detail T 0.8 | 19.6% | 19.2% | 2.5 | 7.0 |
| connect + T 0.8 + cleanest-of-16 | 20.0% | 18.5% | 2.3 | 6.3 |

## Tokenizer floor on v2 (150 test levels, real route locked on the level's own decoded detail)

| Rank R | Tokens M | Numbers | Lock share (exact / 16 levels) | Open-space IoU |
|---|---|---|---|---|
| 256 | 256 | 1.38M | 12.4% / 12.5% | 0.78 |
| 512 | 512 | 5.25M | 7.6% / 7.6% | 0.90 |
| 1024 | 512 | 16.0M | 7.3% / 7.4% | 0.92 |
| 1024 | 1024 | 16.0M | 5.3% / 5.3% | 0.97 |

- With objects and the full guarantee, the real-pair floor at R=256, M=256 is 11.7% (60 levels); a route-anchored code gives 11.6% (no gain).
- The v2 floor is set by the number of tokens, not rank or quantisation. Next: M = 512.

## E3d: v2 with 512 tokens (rank-512 basis, model M, 8,000 steps, batch 48, seed 0)
Run: `results/e3d_m512/20261121-182303` (100 routes; every level playable and checker-verified)

| Condition | Model | Null |
|---|---|---|
| plain N=1 | 13.2% | 12.7% |
| plain N=16 | 9.3% | 9.7% |
| connect N=1 | 25.4% | 29.1% |
| connect N=16 | 20.0% | 17.2% |

- Quality with connect: 2.7 open pockets per level (real 1.0), feature gap 7.9. Visibly richer layouts than M=256.
- The model's detail still does not beat random real detail on v2 by a clear margin. Next: one round of self-training (E3e).

## E3e: one round of self-training on the E3d model (seed 0)
Run: `results/e3e_selftrain/20261121-190352` (1,600 routes x 16 versions sampled; best half by tube-violation rate kept, threshold 0.49; mixed 50/50 with real data; 2,000 steps at lr 3e-4; 44 min. Evaluation on 100 fresh routes; every level playable and checker-verified)

| Condition | Model | Null | E3d model (before) |
|---|---|---|---|
| plain N=1 | 10.7% | 12.3% | 13.2% |
| plain N=16 | 7.6% | 9.4% | 9.3% |
| connect N=1 | 22.1% | 29.9% | 25.4% |
| connect N=16 | 16.3% | 18.2% | 20.0% |

- First v2 run where the model beats the same-N random-detail null at every setting (plain: 13% lower share at N=1, 19% lower at N=16).
- Quality with connect: 2.5 open pockets per level (real 1.0), feature gap 7.1 (E3d 7.9), reachable share 0.81.
- Validation loss on real data rose 1.77 -> 2.25: the model moved toward its own best samples. Report this; check it does not hurt diversity (E6).
- Still one seed and 100 routes. Needs 3 seeds and a paired test before it is a paper claim.

## E3d + E3e over 3 seeds (seeds 1-2 runs: `results/e3d_m512/20261121-201315`, `results/e3e_selftrain/20261121-213441`)
Mean ± sd over seeds 0-2, 100 routes per seed; every level playable and checker-verified. Null = same-N random real detail on the same model's routes.

| Condition | Self-trained model | Null | Model vs null | Before self-training | Null (before) |
|---|---|---|---|---|---|
| plain N=1 | 9.6% ± 1.0 | 12.4% ± 0.6 | 22% lower | 12.3% ± 0.9 | 12.7% |
| plain N=16 | 7.4% ± 0.2 | 9.3% ± 0.1 | 21% lower | 9.0% ± 0.4 | 9.9% |
| connect N=1 | 19.7% ± 2.4 | 28.6% ± 1.7 | 31% lower | 24.5% ± 0.8 | 31.0% |
| connect N=16 | 16.1% ± 0.6 | 17.2% ± 1.2 | 6% lower | 19.5% ± 0.4 | 17.5% |

- Self-training lowers the share on every seed and every setting. The model beats the null on every seed at every setting after self-training.
- The connect N=16 margin is small (seed 2: 15.4 vs 15.9); plain N=16 is the clean headline (7.4 vs 9.3, sd 0.1-0.2).
- Cost: validation loss on real levels rises 1.77 -> 2.16-2.25. With connect, open pockets per level are 2.5 / 3.2 / 3.4 (before: 2.6 / 2.6 / 2.2) and the feature gap is 7.1 / 9.5 / 9.6 (before: 7.9 / 7.6 / 6.4). Self-training trades some realism for route fit; E6 must check diversity.
- Still to do for the paper: paired per-route test (per-route shares are not saved yet), a second self-training round, and a keep-filter that also penalises pockets.

## Format bug found on 22 Nov (affects every E3 to E3f number above)
- The v2 format pads unused route slots with three PAD tokens. The rule table allowed PAD only at the first value of each triple, so the sampler drew uniform random tokens at the other two padded positions: 30 to 40 junk tokens per generated sequence (real data broke the table 30.8 times per sequence).
- Every level above was still repaired and checker-verified, so the playability claims hold. But the model wrote its objects and detail after seeing junk, and self-training learned from junk. The E3d/E3e/E3f model-vs-null numbers above are superseded by E3h.
- Fixed in `ugen/tokens_v2.py`; `tests/test_fullgraph.py` now checks that real training sequences follow every format rule.

## Speed (E3d seed 0 model, RTX 3060 Laptop GPU, 60 levels per row; `results/speed_v2.json`)
Whole 660-token sequence recorded as one CUDA graph (`ugen/fullgraph.py`), Gumbel-max sampling, format rules as tensor ops, plain matmul attention. Best of 16 shares one route and samples 16 detail versions in the same pass.

| Setting | Tokens | Decode + pick | Guarantee + checker | Total median | Total p95 |
|---|---|---|---|---|---|
| plain, N=1 | 174 ms | 2 ms | 5 ms | **185 ms** | 198 ms |
| connect, N=1 | 175 ms | 2 ms | 8 ms | **187 ms** | 224 ms |
| plain, best of 16 | 298 ms | 2 ms | 7 ms | **309 ms** | 339 ms |
| connect, best of 16 | 299 ms | 2 ms | 11 ms | **315 ms** | 375 ms |

- Batch of 500 levels: 36 ms of GPU time per level (about 28 levels per second).
- Same model before this work: 3.05 s per level (Python loop), 0.64 s (per-step CUDA graph). Graph capture costs 5 to 20 s once per process.
- Every one of the 240 levels was playable and accepted by the independent checker.

## E3h: fixed sampler, 3 seeds (E3d base models, then one round of self-training as in E3e)
Runs: `results/e3h_fixed_s0/20261122-151933`, `e3h_fixed_s1/20261122-152950`, `e3h_fixed_s2/20261122-154958`. 100 routes per seed; every level playable and checker-verified.
Best of N ranked by tube violations (as in E3d/E3e). Paired Wilcoxon on per-route shares; pooled = all 300 routes.

### Before self-training

| Condition | Model | Null | Model better on (routes) | Per-seed p | Pooled p (all routes) |
|---|---|---|---|---|---|
| plain N=1 | 14.6% ± 0.6% | 12.8% ± 0.9% | 45% | 0.0391, 0.115, 0.554 | 0.013, n=300 (null lower) |
| plain N=16 | 9.0% ± 0.2% | 9.4% ± 0.5% | 56% | 0.723, 0.0113, 0.477 | 0.083, n=300 (model lower) |
| connect N=1 | 28.1% ± 0.9% | 29.6% ± 0.2% | 40% | 0.77, 0.0982, 0.339 | 0.21, n=300 (model lower) |
| connect N=16 | 19.1% ± 0.3% | 17.6% ± 1.3% | 25% | 3.1e-08, 0.000734, 0.0151 | 7.3e-11, n=300 (null lower) |

### After self-training

| Condition | Model | Null | Model better on (routes) | Per-seed p | Pooled p (all routes) |
|---|---|---|---|---|---|
| plain N=1 | 10.9% ± 0.4% | 11.5% ± 0.6% | 57% | 0.411, 0.0381, 0.137 | 0.01, n=300 (model lower) |
| plain N=16 | 7.7% ± 0.2% | 9.0% ± 0.5% | 64% | 0.000111, 3.69e-06, 0.00206 | 1.2e-11, n=300 (model lower) |
| connect N=1 | 21.4% ± 0.6% | 27.2% ± 2.6% | 49% | 0.643, 0.00502, 0.124 | 0.02, n=300 (model lower) |
| connect N=16 | 16.7% ± 0.4% | 15.0% ± 0.9% | 30% | 1.33e-07, 0.0175, 0.000477 | 9.9e-11, n=300 (null lower) |

- Self-training lowers the share in every setting. Pooled, the self-trained model beats random real detail at plain N=1 (p=0.01), plain N=16 (p=1e-11) and connect N=1 (p=0.02), but loses at connect N=16 (16.7% vs 15.0%).
- Validation loss on real data still rises (1.77 -> 2.19-2.31), so the junk tokens were not its cause. Quality with connect is close to the base model (pockets 2.7-3.0 vs 2.2-2.8, feature gap 7.6-8.6 vs 6.2-8.1).

## E3i: rank by the real objective, 3 seeds (headline result)
Runs: `results/e3i_share_s0/20261122-160046`, `e3i_share_s1/20261122-161252`, `e3i_share_s2/20261122-162455`.
Best of N picks the candidate with the lowest guarantee share after the full guarantee (every candidate guaranteed on a 12-process CPU pool, `ugen/share_pool.py`); the null gets the same rule. The self-training keep-filter uses the same score under connect. Same E3d base models and recipe otherwise.

### Before self-training

| Condition | Model | Null | Model better on (routes) | Per-seed p | Pooled p (all routes) |
|---|---|---|---|---|---|
| plain_share N=1 | 14.6% ± 0.6% | 12.8% ± 0.9% | 45% | 0.0391, 0.115, 0.554 | 0.013, n=300 (null lower) |
| plain_share N=16 | 7.5% ± 0.4% | 7.6% ± 0.5% | 51% | 0.621, 0.181, 0.964 | 0.6, n=300 (model lower) |
| connect_share N=1 | 28.1% ± 0.9% | 29.6% ± 0.2% | 40% | 0.77, 0.0982, 0.339 | 0.21, n=300 (model lower) |
| connect_share N=16 | 14.6% ± 0.4% | 10.6% ± 0.4% | 13% | 2.23e-14, 6.6e-14, 6.47e-16 | 4.4e-41, n=300 (null lower) |

### After self-training

| Condition | Model | Null | Model better on (routes) | Per-seed p | Pooled p (all routes) |
|---|---|---|---|---|---|
| plain_share N=1 | 10.6% ± 0.6% | 12.1% ± 1.0% | 61% | 0.00953, 0.0014, 0.201 | 2.7e-05, n=300 (model lower) |
| plain_share N=16 | 6.4% ± 0.3% | 7.2% ± 0.5% | 63% | 0.0011, 3.07e-06, 0.013 | 8.6e-10, n=300 (model lower) |
| connect_share N=1 | 20.5% ± 0.4% | 28.0% ± 2.6% | 54% | 0.00558, 8.37e-05, 0.915 | 0.00014, n=300 (model lower) |
| connect_share N=16 | 11.9% ± 0.1% | 10.2% ± 0.4% | 29% | 9.79e-06, 0.000383, 1.46e-07 | 2e-14, n=300 (null lower) |

- Lowest shares of any run: plain best of 16 6.4%, connect best of 16 11.9% (E3h: 7.7%, 16.7%).
- The self-trained model beats random real detail with p < 0.001 pooled at plain N=1, plain N=16 and connect N=1 (connect N=1: 20.5% vs 28.0%, a 27% lower share).
- Connect N=16 is the one loss (11.9% vs 10.2%): picking the best of 16 helps random real detail far more (28.0% -> 10.2%) than the model (20.5% -> 11.9%).
- Validation loss 2.21-2.32; quality with connect: pockets 2.9 per level (real 1.0), feature gap 8.4, reachable 0.76.
- Self-training with real-share ranking takes about 9 min per seed (sampling plus 25,600 guarantees on the CPU pool, then 2,000 steps).

## E3j: detail temperature on the E3i model (seed 0, connect, best of 16 by real share; stopped after seed 0)
| Detail temperature | Model N=1 | Model N=16 | Null N=16 | Feature gap |
|---|---|---|---|---|
| 1.0 | 20.2% | 11.9% | 10.4% | 8.4 |
| 1.25 | 21.6% | 11.7% | 10.4% | 8.5 |
| 1.5 | 21.8% | 11.5% | 10.4% | 8.3 |
| 1.8 | 21.7% | 11.4% | 10.4% | 8.2 |
- Hotter detail sampling narrows the connect N=16 gap only slightly (1.55 -> 1.04 points) and costs a little at N=1. The gap is not about token-level diversity; next check what the null's winning real layouts have in common (density, room count) and whether the model can be conditioned toward it.

## Viewer
`demo/dungeon_viewer.html` (artifact version 7): 18 dungeons from the E3i self-trained models (6 per seed, connect, best of 16 by real share) plus 2 real levels. Replaces the earlier dungeons drawn with the buggy sampler.

## Diagnosis of the connect best-of-16 loss (22 Nov, `results/diag_connect/`, `scripts/diag_decode.py`)
Every candidate's guarantee breakdown dumped for the E3i seed 0 model (100 routes, 16 model + 16 null candidates each).
- Model raw layouts have 20 separate air regions (null 6), of which 11 are specks under 8 cells (null 1). Cleanup must fill them: the model's best-of-16 winners need 54 cleanup cells, the null's 18. That is nearly all of the gap.
- The null's 16 candidates per route spread three times wider (share sd 0.157 vs 0.056), so its best of 16 gains more from selection.
- Logit smoothing makes both worse. Decoding only the first k detail tokens (the tensor-train detail is ordered coarse to fine; the rest set to zero) removes the specks while the null keeps all 512:

| Model detail tokens | Model N=16 | Null N=16 (512) | Model better on | Feature gap of winners (null 5.0) | Air regions |
|---|---|---|---|---|---|
| 512 | 11.9% | 10.4% | 27% | 9.0 | 20 |
| 256 | 10.6% | 10.4% | 42% | 6.9 | 12 |
| 192 | 10.1% | 10.4% | 55% | 5.7 | 10 |
| 128 | 9.5% | 10.4% | 61% | 4.8 | 7 |

- k=128 was chosen on seed 0's routes; seeds 1 and 2 are held out for that choice.
- The sampler stops after the kept tokens (`FullGraphSampler(stop=...)`, tested to equal the prefix of a full run), so a level is 275 tokens instead of 660.

## E3k: E3i self-trained models, 128 detail tokens (eval only, 3 seeds; null keeps 512)
| Condition | Model | Null | Model better on | Per-seed p | Pooled p (300 routes) |
|---|---|---|---|---|---|
| connect N=1 | 17.4% ± 0.6 | 28.0% ± 2.6 | 66% | 1.5e-06, 1.9e-07, 0.03 | 6e-13 (model lower) |
| connect N=16 | 9.5% ± 0.1 | 10.2% ± 0.4 | 57% | 0.021, 0.0017, 0.9 | 0.001 (model lower) |
| plain N=1 | 12.9% ± 0.8 | 12.1% ± 1.0 | 48% | 0.7, 0.45, 0.097 | 0.53 (tie) |
| plain N=16 | 7.2% ± 0.2 | 7.2% ± 0.5 | 47% | 0.59, 0.17, 0.13 | 0.68 (tie) |
| connect N=16, null also 128 | 9.5% | 13.2% | 87% | all < 1e-12 | 2e-40 |
- Without cleanup (plain), the fine tokens help the model fit the route, so plain is best at 512 tokens (E3i) and connect at 128.

## E3l: self-training with 128 detail tokens, 3 seeds (final model for connect)
Runs: `results/e3l_keep_selftrain_s0/20261122-213321
20261122-221552`, `s1/20261122-214727`, `s2/20261122-220037`. As E3i (E3d base, keep-filter by real share under connect), but the filter and the evaluation decode 128 detail tokens.

### Before self-training

| Condition | Model | Null | Model better on (routes) | Per-seed p | Pooled p (all routes) |
|---|---|---|---|---|---|
| plain_k128 N=1 | 19.0% ± 0.9% | 12.8% ± 0.9% | 31% | 1.07e-06, 1.05e-06, 3.27e-05 | 6.3e-16, n=300 (null lower) |
| plain_k128 N=16 | 8.7% ± 0.4% | 7.6% ± 0.5% | 33% | 3.13e-06, 0.00206, 2.9e-05 | 6.8e-12, n=300 (null lower) |
| connect_k128 N=1 | 24.4% ± 1.0% | 29.6% ± 0.2% | 52% | 0.0443, 0.984, 0.0989 | 0.045, n=300 (model lower) |
| connect_k128 N=16 | 11.7% ± 0.4% | 10.6% ± 0.4% | 37% | 6.95e-05, 0.0159, 0.00547 | 1.5e-07, n=300 (null lower) |

### After self-training

| Condition | Model | Null | Model better on (routes) | Per-seed p | Pooled p (all routes) |
|---|---|---|---|---|---|
| plain_k128 N=1 | 13.6% ± 0.3% | 11.7% ± 0.5% | 46% | 0.0283, 0.085, 0.66 | 0.012, n=300 (null lower) |
| plain_k128 N=16 | 6.9% ± 0.1% | 6.9% ± 0.1% | 47% | 0.63, 0.194, 0.762 | 0.23, n=300 (null lower) |
| connect_k128 N=1 | 18.1% ± 0.5% | 28.6% ± 1.7% | 64% | 7.57e-05, 7.25e-05, 3.92e-05 | 4.2e-12, n=300 (model lower) |
| connect_k128 N=16 | 9.2% ± 0.2% | 10.0% ± 0.1% | 61% | 0.018, 0.019, 0.0018 | 6.5e-06, n=300 (model lower) |

- Final result for the connect pipeline: the self-trained model beats random real detail at N=1 (18.1% vs 28.6%, p=4e-12) and N=16 (9.2% vs 10.0%, p=7e-06), and each seed is significant on its own at N=16 (p=0.018, 0.019, 0.002).
- Realism with connect matches real detail: feature gap 4.1-5.2 (real-detail winners 5.0), pockets 2.1-2.5 per level, reachable 0.74-0.82.
- Plain at 128 tokens ties; the plain claim rests on E3i at 512 tokens.

## Speed of the final pipeline (`scripts/speed_v3.py`, E3l seed 0 model, connect, 60 levels each, all checker-verified; same session, warm GPU)
| Setting | 512 detail tokens | 128 detail tokens |
|---|---|---|
| One version | 308 ms | 146 ms |
| Best of 16, pick by tube violations | 450 ms | 191 ms |
| Best of 16, pick by real share (12-process CPU pool) | 506 ms | 217 ms |
| Batch of 250 (tokens only) | 112 levels/s | 460 levels/s |
- Absolute times depend on GPU temperature (a cool GPU gave 187 ms for one 512-token level this morning); the 2-4x gain from 128 tokens holds in the same session.

## Viewer (artifact version 8)
18 dungeons from the E3l models (6 per seed, 128 detail tokens, connect, best of 16 by real share) plus 2 real levels.

# Overnight run, 22-23 Nov (everything except Dream-Cubed; figures in `results/figures/`)

## E2: rate-distortion, TT vs dense PCA (32³, 3 resampled fit sets of 4,000 levels, 200 test levels; `results/e2_rd/`, F6)
| Basis | Numbers stored | Open-space IoU | Lock share (real route) |
|---|---|---|---|
| TT R=256, 256 columns | 1.38M | 0.68 | 12.2% |
| TT R=512, 512 columns | 5.25M | **0.83** | **7.7%** |
| TT R=1024, 512 columns | 14.4M | 0.84 | 7.5% |
| PCA 16 columns | 1.57M | 0.12 | 56% |
| PCA 64 columns | 6.29M | 0.40 | 22% |
| PCA 256 columns | 25.2M | 0.71 | 11.3% |
- At equal columns TT and PCA are the same quality (128: IoU 0.57 vs 0.57; 256: 0.71 vs 0.71). At equal numbers stored TT is far better: PCA needs 5 to 18 times more numbers for the same quality. Seeds agree to within 0.003 IoU.
- No basis decodes a playable level without the lock (round-trip playable 0% everywhere); the lock share is the honest quality measure.

## E12: resolution scaling (scaled v2 rules, 2,000 training + 100 test levels per size; `results/e12_scaling/`, F6b)
| Size | TT R=512: numbers, IoU, fit time, peak GPU | Best PCA: numbers, IoU, fit time, peak GPU |
|---|---|---|
| 16³ | 3.1M, 0.98, 2 s, 0.6 GB | 3.1M (256 cols), 0.94, 0.3 s, 0.3 GB |
| 32³ | 5.2M, 0.79, 5 s, 0.8 GB | 25.2M, 0.64, 0.7 s, 0.4 GB |
| 64³ | 7.3M, 0.59, 14 s, 0.8 GB | 201M, 0.46, 15 s, 1.7 GB |
| 128³ | 9.4M, 0.51, 81 s, 0.8 GB | 1.6 billion, 0.42, 35 min, 12.4 GB (over the 6 GB GPU; Windows spilled into shared system memory) |
- The TT basis grows slowly with size (5.2M to 9.4M from 32³ to 128³) and stays under 1 GB of GPU memory; the PCA basis grows with D³. At 128³ a TT basis 170 times smaller than the best PCA basis is still more accurate.
- Under "same rules" the open fraction falls with size (rooms stay 3 high): 9% at 16³, 0.3% at 128³. That, not the basis, is why IoU falls with size for both.

## E4: share against training steps (fresh models, E3d recipe, 3 seeds, no self-training; connect, 128 tokens, best of N by real share; F4)
| Steps | Model N=1 | Null N=1 | Model N=16 | Null N=16 |
|---|---|---|---|---|
| 250 | 28.5% | 24.3% | 14.3% | 9.0% |
| 1,000 | 30.6% | 28.1% | 14.0% | 8.5% |
| 2,000 | 26.8% | 27.3% | 11.9% | 9.5% |
| 4,000 | 25.7% | 27.5% | 11.9% | 10.1% |
| 8,000 | 24.4% | 29.6% | 11.7% | 10.3% |
- At N=1 the model passes the same-run null at about 2,000 steps and leads on all seeds at 8,000. At N=16, without self-training, it never catches the null (the gap shrinks from 5 points to 1.4); self-training is what wins N=16 (E5, E6). Gains flatten after about 3,000 steps.

## E5: who-built ladder (same 100 real test routes and objects for every row, 3 seeds = 300 paired routes; F5)
| Condition | N=1 | N=16 | Ours (self-trained) better on, N=16 | p vs ours |
|---|---|---|---|---|
| B2 real pair (own detail) | 16.9% | (one detail) | 43% at N=1 | 1e-5 (B2 better) |
| **Ours, self-trained (E3l)** | **21.1%** | **11.1%** | | |
| Ours, before self-training (E3d) | 26.9% | 13.2% | 77% | 4e-26 |
| B1 random real detail (512 tokens) | 30.5% | 12.6% | 70% | 3e-14 |
| B4 PCA tokenizer (128 columns, same model and recipe) | 26.1% | 13.5% | 80% | 1e-28 |
| B3 no-route transformer (route by BFS on its decode) | 42.7% | 14.9% | 82% | 4e-28 |
- Every level in every condition playable and checker-verified. Writing the route first halves the repair at N=1; the TT tokenizer beats PCA at the same column count at N=16.
- B3 and B4 have no self-training. Against ours before self-training (equal recipe): at N=16 ours 13.2% vs PCA 13.5% and no-route 14.9%; at N=1 PCA (26.1%) ties ours (26.9%) and no-route is far worse (42.7%).

## E6: best of N, before and after self-training (connect, 128 tokens, real-share pick, 3 seeds, 300 routes; F7)
| N | Model before | Null before | Model after | Null after | p (after) |
|---|---|---|---|---|---|
| 1 | 23.2% | 29.1% | **17.2%** | 27.6% | 2e-13 |
| 4 | 15.2% | 14.9% | **11.6%** | 14.1% | 3e-8 |
| 16 | 12.0% | 10.6% | **9.2%** | 9.9% | 5e-5 |
| 64 | 9.8% | 8.7% | 7.8% | 8.1% | 0.06 (not significant) |
- Variety and novelty (300 levels per row; `results/e6_variety/`): copy rate 0% for every model row (nearest-training IoU median 0.29-0.34; held-out real 0.30); unique routes 100%; variety 0.91-0.95 (real 0.95), falling slowly with N; 1-NNA 0.59-0.63 (real 0.49, ideal 0.50); TPKL 0.40-0.43 (random real detail 0.25).
- Metric sanity (all-rock must score worst): 1-NNA and TPKL pass; **feature gap fails** (all-rock 6.0, noise 1,506). Use 1-NNA and TPKL as the realism metrics; report feature gap only between generated sets.

## E7: guarantee fuzz (`results/e7_fuzz/`)
- 100,000 random cases (noise at 5-95% open, all-rock, all-air, smooth blobs, real levels; random 2-8 waypoint routes; 0-2 key/door pairs, 0-3 chests, 0-4 hazards; half with connect): **0 failures**. Every case playable and accepted by the independent checker replay. The staircase repair fallback was used in 52-53% of cases; 6 ms median per case, 163 ms p95.

## E9: endless chains (final E3l seed 0 model, no chunk training; 20 chains x 100 chunks per mode; F8)
| Mode | Chains replaying end to end | ms per chunk (batch 1, best of 16, all stages) | Guarantee share | Stitch change | Seam TPKL vs interior | Variety in chain |
|---|---|---|---|---|---|---|
| Ours (entrance forced by prefix) | **20 / 20** | 121 median, 220 p95 | 9.9% | 1.1% of the face | 0.086 | 0.91 |
| B5 (free route, entrance prepended) | 20 / 20 | 126 median, 238 p95 | 9.3% | 1.1% | 0.082 | 0.91 |
- All 4,000 chunks replay and every seam is a single walkable step: the gate (all 100-chunk chains for 20 seeds replay) passes.
- Forcing the entrance does not help here (B5 slightly lower share and seam TPKL): the model was never trained on chunks (no FACE/DEPTH data), so a forced first waypoint is out of distribution. The depth-difficulty control needs chunk training and was not run.

## E10: per-bond analysis of the R=512 basis (4,000 fit levels, 300 test levels; F9, F10)
- Rank for 99% of the Gram energy at bonds 1-5: dungeons 6 / 32 / 146 / 450 / 194; smooth blobs 7 / 47 / 311 / 1,509 / 251; noise 7 / 53 / 418 / 2,907 / 232. Dungeons are far more compressible at the middle bonds.
- Truncating one bond to rank 4 (others full): detail error (TPKL) rises most at bond 3 (0.29 to 5.0) and bond 2 (1.9); wall-surface F1 falls from 0.88 to near 0 at bonds 2-4. Layout error rises similarly at bonds 1-4 (0.025-0.027) and less at bond 0 (0.014). Detail sits at the middle-to-fine bonds; "early bonds hold layout" is only partly supported. Stair-cell F1 is 0 even for the full basis (stairs too rare to survive decoding) and is not informative.

## E11: speed protocol (final E3l seed 0 model, 128 detail tokens, connect; 500 levels per row; `results/speed_v3_k128.json`)
| Setting (RTX 3060 Laptop, CUDA graph) | Median | p95 |
|---|---|---|
| One level, N=1 | **82 ms** | 125 ms |
| One level, best of 16 (tube pick) | 115 ms | 181 ms |
| One level, best of 16 (real-share pick, 12 CPU workers) | **136 ms** | 258 ms |
| Batch of 500, tokens | **2.0 ms per level (511 levels/s)** | |
- All 1,500 levels playable and checker-verified. The GPU was cool for this run; warm-GPU runs earlier were up to 2x slower.
- CPU row (2 threads, no GPU, 20 levels; `results/speed_cpu.json`): 730 ms median per level at N=1 (890 ms p95), 1.27 s at best of 16 (1.33 s p95).

## E8: keys, doors, danger, chests (final E3l models, best of 16, connect, 3 seeds x 100 routes = 300 levels; `results/e8_objects_s*/`)
| Measure | Value |
|---|---|
| Playable and checker-verified | 300 / 300 |
| Keys collected in order | 100% |
| Doors necessary before the guarantee | 216 / 289 (75%) |
| Doors necessary after sealing | **280 / 289 (97%)** |
| Cells sealed (share of open cells) | 0.05% |
| Hazards moved off the route, per level | 0.81 |
| Chests moved to a reachable floor cell, per level | 1.12 |
| Chests reachable in the final level | 465 / 473 (98.3%) |
| Edge-disjoint start-goal paths | 1 in every level (one 1-wide staircase per floor pair, by the generator's design) |
| Cycle rank (loops in the walkable graph) | 732 per level (rooms are open grids) |
- 8 chests (1.7%) end unreachable: chests are placed on reachable cells before door sealing, and sealing a bypass can cut one off. Fix: re-check chests after sealing (move or drop). 9 doors (3%) stay unnecessary after sealing (the min cut found no valid seal).

## Not run
- Dream-Cubed (held as asked). E13 IBM hardware (needs a go-ahead to use the IBM quota). E14 Godot demo (Tarun; Godot not installed). E9 depth control (needs chunk training).

## Morning fixes, 23 Nov (08:50 to 09:10)
**Chest fix (ugen/guarantee_v2.py).** The 8 unreachable chests were not caused by sealing alone: a chest blocks its own cell, so a chest placed in a 1-wide corridor can wall off another chest. The guarantee now re-checks every chest with all chests in place (after sealing), moves a cut-off chest to the nearest cell that keeps every chest and the goal reachable, else drops it, and repeats until stable. 22 tests pass.
- E8 rerun (same 300 levels, 3 seeds): **chests reachable 472 / 472 (100%)**, was 465 / 473; one chest dropped. Doors necessary after sealing unchanged at 280 / 289; keys in order 100%; all 300 playable and checker-verified.
- E7 fuzz rerun with the new code: **20,000 cases, 0 failures** (`results/e7_fuzz/`, latest).

**E3m: final model on fresh routes** (route_offset 50000: routes never seen when the 128-token cut was chosen; 3 seeds x 100 routes, connect, real-share pick; `configs/e3m_fresh_s*.yaml`).
| Seed | Model N=1 | Null N=1 | p | Model N=16 | Null N=16 | p |
|---|---|---|---|---|---|---|
| 0 | 16.2 | 29.7 | 4e-8 | 8.6 | 9.6 | 6e-4 |
| 1 | 21.0 | 28.3 | 0.013 | 9.5 | 10.6 | 5e-3 |
| 2 | 17.8 | 26.6 | 3e-5 | 9.5 | 10.5 | 3e-4 |
| **Pooled (300 routes)** | **18.3** | **28.2** | **1.5e-12** | **9.2** | **10.2** | **1.1e-8** |
- Model better on 66% (N=1) and 64% (N=16) of routes. The 128-token choice is not a seed-0 artefact: the connect result holds on fresh routes for every seed.

**Plain mode at 128 tokens (already in E3l, now read out).** The final model *loses* plain mode at 128 tokens: N=1 13.3 / 14.0 / 13.4% vs null 11.1 / 11.7 / 12.4% (seeds 0-2); N=16 6.8 / 7.0 / 7.1% vs 6.7 / 6.9 / 7.0% (a tie). Plain-mode wins exist only at 512 tokens (E3i). One setting cannot carry both claims; the paper should lead with connect mode (the deployed pipeline) and report plain mode at 512 tokens as a secondary result, saying why (without connect, fine tokens fill isolated pockets that 128 tokens cannot express).

**Sample-equivalence (from E6 per-route shares, log-linear interpolation between the null's N = 1, 4, 16, 64).** After self-training one model sample is worth about **2.9** null samples at N=1, 2.3 at N=4, 1.7 at N=16 and 1.2 at N=64 (extrapolated). Before self-training: 1.8 at N=1, then 1.0, 0.7, 0.5. Use this to answer "just sample more random detail".

**Feature gap retired.** It fails the all-rock sanity rule (E6), so the paper uses 1-NNA and tile-pattern KL only; feature-gap numbers above stay as internal history.

**Citations checked online** (`paper/refs_missing.bib`): Li FDG'26 regime map (5 pages, DOI 10.1145/3815598.3815669, hosted in the PCG Workshop archive), Scaffold Diffusion (Jung, arXiv 2509.00062, NeurIPS 2025 listing), level generation with quantum reservoir computing (Ferreira, Fromholz, Shaji, Wootton, arXiv 2505.13287; Wootton is last author), TT-PCA (Wang, Aggarwal, Aeron, Pattern Recognition Letters 2019), Sturgeon (Cooper, AIIDE 2022), ASP for PCG (Smith and Mateas, TCIAIG 2011).
- **Li 2026 is a weak precedent for skipping a human study**: it is a 5-page paper with no human study, and its own limitations say visual quality "requires separate evaluation".

## Door fix and E9 chunk training, 23 Nov (10:20 onwards)
**Door fix (ugen/guarantee_v2.py).** After sealing, a door that is still not necessary is dropped together with its key, the remaining doors are re-checked, and this repeats until every door left is necessary. 22 tests pass.
- E8 rerun (same 300 levels): **doors necessary 278 / 278 (100%)**; 11 of 289 pairs dropped (2 more than the 9 flagged before, because dropping one door can make another unnecessary). Chests reachable 471 / 471. Playable, checker-verified and keys in order: 300 / 300. Guarantee share unchanged (9.2-9.5%).
- E7 fuzz with the new code: 20,000 cases, 0 failures.

**E9 chunk training (scripts/e9_chunks.py, ugen/generator_chunk.py).** 20,000 train / 1,000 test chunks with an entrance on the entrance face, an exit on an exit face and the spec v5 difficulty schedule (floors, key/door probability, hazard count by depth bin). Deviation from the spec: chunks are built directly as 32^3 levels, not cut from a 32 x 32 x 32n dungeon. The final model (E3l seed 0) was fine-tuned 6,000 steps on an equal mix of chunk and standalone sequences (24 min). Validation loss: chunks 3.03 -> 1.71, standalone 2.33 -> 1.76. The standalone claims stay on E3l; this model is used only for endless mode.

**E9 depth control (scripts/e9_depth.py; 100 chunks per depth bin, the same 100 entrances for every bin, best of 16, connect).** Every chunk checker-verified; the model ends its route on an allowed exit face in 90% of chunks.
| Measure (final level) | Bin 0 | 1 | 2 | 3 | Spearman rho | p | Shuffled-depth null mean abs rho | rho in the training data |
|---|---|---|---|---|---|---|---|---|
| Height changes along the witness | 6.4 | 11.5 | 13.4 | 15.2 | **+0.46** | 2e-22 | 0.04 | +0.59 |
| Hazard zones | 0.52 | 1.07 | 1.60 | 2.24 | **+0.50** | 2e-26 | 0.04 | +0.43 |
| Key-door pairs | 0.29 | 0.52 | 0.90 | 1.13 | **+0.44** | 2e-20 | 0.04 | +0.53 |
| Witness length (A* bot walk) | 46.2 | 52.1 | 48.6 | 45.7 | -0.09 | 0.09 (n.s.) | 0.04 | +0.57 |
| Guarantee share | 16% | 16% | 13% | 12% | -0.29 | 6e-9 | 0.04 | |
- The DEPTH token steers height changes, hazards and key-door pairs about as strongly as the data schedule does. It does not steer route length: the model's routes stay 46-52 steps while the data's grow from 57 to 104. Claim depth control for difficulty features, not for length.

**E9 endless chains with the chunk model (20 chains x 100 chunks per mode).**
| Mode | Chains replaying | Guarantee share | Seam TPKL vs interior | Stitch change | Variety | Exit written by the model |
|---|---|---|---|---|---|---|
| Ours (FACE, DEPTH and entrance in the prefix) | **20 / 20** | **11.7%** | 0.075 | 1.0% | 0.92 | 92% |
| B5 (free route, entrance prepended) | 20 / 20 | 12.3% | 0.073 | 0.9% | 0.93 | 0.3% |
- With chunk training, forcing the entrance now helps: lower guarantee share on 20 paired chains (p = 0.008, Wilcoxon). Seam TPKL is equal (p = 0.57). Before chunk training it did not help (9.9% vs 9.3%).
- Shares are higher than the earlier chains (9-10%) because depth rises along the chain: from chunk 6 on every chunk is bin 3 (3 floors, more doors and hazards), so the two runs are not comparable. Timing: 156 ms per chunk median for ours; the GPU ran hot (76 C) during these runs, so ms here are not comparable to E11 or between modes. F8 redrawn from this run.

## Dropped (23 Nov)
- **E14 Godot demo**: Tarun's part and Godot is not installed here; the 3D web viewer stands in for the demo.
- **Human study**: cannot be run by us without participants (and likely ethics approval); the paper argues from automatic metrics (1-NNA, TPKL, copy check, variety) and states the lack of a human study as a limitation.
- **Long-mode chunk cutting**: first replaced by directly built chunks, then done as the spec says (next section); the cut-chunk model is the final endless model.
- **Exit-face masking during sampling** (spec 6.3): not needed; the model writes an allowed exit itself in 90-92% of chunks and the rest get an appended exit cell.
- **Plain mode at 128 tokens as a headline**: it loses (see Morning fixes); plain mode stays at 512 tokens as a secondary result.
- Still held as asked: Dream-Cubed, E13 IBM hardware, paper writing.

## E9 with chunks cut from long dungeons (spec long mode), 23 Nov 11:40-12:25
**Generator (ugen/generator_long.py).** Straight 32 x 32 x 32n dungeons (n = 3-6) along x, one segment per chunk with its own floors and the depth schedule (chain index starts at a random 0-4). At every cut a room straddles the cut on the crossing floor and the route crosses through it once, so the previous exit and the next entrance have the same (z, y). Objects are placed per chunk after cutting (nothing straddles a cut; every door necessary, every chunk playable entrance to exit). Each chunk is rotated to travel +x, -y or +y; chunks run straight through (exit opposite the entrance). 20,000 train / 1,000 test chunks (data/chunklong_*.npz) in 115 s.
**Model.** E3l seed 0 fine-tuned 6,000 steps on cut chunks + standalone (14 min): validation loss chunks 3.07 -> 1.74, standalone 2.33 -> 1.75. `results/e9_chunks_long/20261123-115403/model_chunk.pt` is the final endless model.

**Seam reference (scripts/e9_seams.py; groups of 99 seams and 100 interiors, as in one chain).**
| Seams | Seam TPKL vs interior (lower = more like the inside of a level) |
|---|---|
| Real cut seams (consecutive chunks of one long dungeon) | **0.035** (sd 0.006) |
| Fake seams (chunks of two different dungeons glued) | 0.044 (sd 0.004) |
| Chains, direct-chunk model, ours / B5 | 0.075 / 0.073 |
| **Chains, cut-chunk model, ours** | **0.048** |
| Chains, cut-chunk model, B5 | 0.072 |
- Training on cut chunks brings the seams most of the way to real seams (0.075 -> 0.048; real 0.035). The gain comes from the entrance prefix: B5 on the same model stays at 0.072. Ours is lower on 20 of 20 paired chains (p = 2e-6).
- The metric separates real from fake seams only weakly (0.035 vs 0.044), so report it with this reference, not alone.

**Depth control (cut-chunk model, 100 chunks per bin).** Height changes rho +0.42 (6.3 -> 14.6 by bin), hazards +0.48 (0.57 -> 2.23), key-door pairs +0.40 (0.28 -> 1.00), all p < 1e-15; shuffled-depth null |rho| 0.04. Route length again not controlled (rho +0.01; data +0.53). All chunks checker-verified; the model writes an allowed exit in 93%.

**Chains (20 x 100 chunks per mode, cut-chunk model).**
| Mode | Chains replaying | Guarantee share | Seam TPKL | Exit written by the model | ms per chunk (median) |
|---|---|---|---|---|---|
| Ours (FACE, DEPTH, entrance in the prefix) | **20 / 20** | 12.1% | **0.048** | 95% | 153 |
| B5 (free route, entrance prepended) | 20 / 20 | 12.1% | 0.072 | 0.1% | 155 |
- Trade-off against the direct-chunk model: seams are much better (0.048 vs 0.075), but the small guarantee-share advantage of the entrance prefix (11.7 vs 12.3% there) is gone here (12.1 vs 12.1%, p = 0.99). Chains now mostly run straight (training chunks run straight through), as the spec's long mode implies.
- Paper claim for endless mode: every chain is playable for any length; the entrance prefix makes seams close to real cut seams; depth steers height changes, hazards and key-door pairs. F8 redrawn from this run.

## Dead-space fix, 23 Nov evening (every floor cell reachable)
**Problem (found on the one-dungeon showcase).** The guarantee only promised a start-to-goal walk. Generated levels kept sealed-off rooms: on fresh routes only 79% of walkable cells were reachable from the start (real levels 99%) and there were 2.24 separate open regions per level (real 1.0). In the showcase, the whole middle floor was unreachable. The cleanup's prune and connect rules test air connectivity to the route, not walk connectivity, so a room touching the route's air but with no step in stayed.

**Fix (`fix_dead_space` in ugen/guarantee_v2.py, run after objects, sealing, door drop and chest re-check).** Every walkable cell must be reachable from the start (chests and hazards stand on reachable floor, so they are ignored for this test). Tiny regions (under 6 floor cells) are filled column by column up to the rock. Larger regions, largest first, are joined by a passage carved with the route lock (stairs where needed) when that keeps the level playable, keeps every necessary door necessary and loses no reachable cell (up to 4 tries, 0.15 s budget); otherwise their air columns are filled. Air bubbles with no usable floor are filled. Filling only touches air no reachable walk uses. Hazard zones with no reachable floor are dropped (decoration). New test `test_no_unreachable_floor`; 23 tests pass.

| Check | Result |
|---|---|
| Real test levels (100), mean guarantee share | 0.4% (one real level with an unreachable room is joined with 0.4% change) |
| Fuzz, 20,000 cases | 0 failures (401 s on 12 workers; noisy grids are slower now) |
| Fresh routes (E3n = E3m rerun, 300 routes): floor reachable | **100%** (was 79%; real 99%) |
| Open regions per level | **1.0** (was 2.24; real 1.0) |
| Model vs null, N=1 | **21.3% vs 31.3%**, p = 4e-10, model better on 65% (was 18.3% vs 28.2%) |
| Model vs null, N=16 | **10.3% vs 11.2%**, p = 2e-6, model better on 65% (was 9.2% vs 10.2%) |
- Shares rise for both model and null because joining rooms is now counted as guarantee work; the model keeps its lead.
- Every number above this section that uses the guarantee (E3l evals, E5, E6, E8, E9, E11) was made with the old guarantee and should be rerun before it goes in the paper.

## Full rerun with the final guarantee, 23 Nov 20:01-23:06 (these numbers replace every earlier guarantee number)
Chain: `scripts/run_rerun_deadspace.sh`; logs in `results/rerun_logs/`; all tables in `results/final_tables.md`
(generated by `scripts/collect_results.py`); clean summary in `docs/RESULTS.md`. E3i seed 1 and the E9 chains stopped
silently once (hot GPU, 87 C) and were rerun; every step's log ends with "done".
- **Connect (E3l eval, 300 routes):** N=1 21.1% vs 31.0% (p = 1e-10); N=16 10.6% vs 11.0% (p = 0.04 pooled; per seed
  0.79, 0.13, 0.06). Fresh routes (E3n): N=16 10.3% vs 11.2%, p = 2e-6, every seed p < 0.03.
- **Plain mode now loses:** 512 tokens N=1 26.8% vs 24.2%, N=16 13.6% vs 10.1% (p = 9e-32); 128 tokens N=16 10.1% vs
  9.7%. The earlier plain-mode wins came from levels that kept sealed-off rooms. Plain mode is dropped as a claim.
- **E6 after self-training:** 20.0/32.3, 13.3/15.7, 10.4/10.9, 8.8/8.8 at N = 1, 4, 16, 64 (p 9e-12, 8e-8, 3e-3, 0.62).
  Sample equivalence 2.8x, 2.0x, 1.4x, 1.0x. Before self-training the model wins only at N=1.
- **E5:** ours self-trained 21.4% / 11.3%; random detail 32.2% / 12.9%; PCA tokenizer 26.5% / 13.7%; no-route 46.3% /
  15.5%; ours before self-training 27.4% / 13.4%; real pair 17.1%. B3/B4 models reused from the 22 Nov run.
- **E4:** N=1 model passes the null at about 3,000 steps (8,000: 27.9% vs 32.3%); N=16 never without self-training.
- **E8:** doors 278/278 necessary (11 dropped), chests 471/471, keys in order 100%; 354 of 574 hazard zones kept (the
  rest had no reachable floor). Correction: cycle rank is 244 per level, not 732 (the old table added three seed means).
- **E2:** TT R=512 lock share 9.0% (was 7.7%), PCA 64 columns 24.4% (was 22%); IoU and the 5-18x conclusion unchanged.
- **E9 (cut-chunk model):** ours 20/20 chains, share 14.9% vs B5 19.1% (p = 2e-6), seam TPKL 0.042 vs 0.077 (20/20
  chains); depth: height changes rho +0.42, key-door pairs +0.40, model-written hazards +0.48 (+0.30 after floorless
  zones are dropped), route length +0.01.
- **E6 variety:** copies 0%, variety 0.90-0.94, 1-NNA 0.59-0.64, TPKL 0.38-0.42 (unchanged in substance).
- **E7:** 100,000 cases, 0 failures. **E11:** 110 ms (N=1), 237 ms (best of 16 by share), 473 levels/s batched; CPU
  1.08 s / 1.91 s.
- Viewer artifact NCWJJ1iwoGuaqskhuQbwdT version 9 and the one-dungeon viewer show dungeons from the final guarantee.

## Task 1: the version without TT (PCA tokenizer) self-trained, 29 Nov 04:03-04:37 (unattended run)
The E5 B4 PCA models (`results/e5_ladder/20261122-230124/model_B4_pca_seed{0,1,2}.pt`, 128 dense PCA columns,
`data/basis_v2_pca128_fit4000.pt`) were self-trained with the E3l recipe (1,600 routes, best of 16 by real share, keep the
better half, 2,000 steps) and evaluated like the TT model. New option in `scripts/e3_v2.py`: `tokenizer: pca` (model on
PCA codes, quantiser fitted on the PCA training codes as in E5); the **null stays random real TT detail with all 512
tokens**, the same null as the TT rows. Configs `pca_selftrain_s*`, `pca_e3n_s*`, `e6_bestofn_pca_s*`; chain
`scripts/run_task1.sh`; variety `python -u e6_variety.py pca` (run `e6_variety_pca`). E6 seed 0 stopped silently once
right after loading the model (GPU 61 C, so not heat) and passed on the automatic rerun; every log ends with "done".
Routes are written by each model, so TT and PCA rows are compared through their own paired null, not route by route.

| Condition (connect, 128 tokens, 300 routes) | TT model / null (p) | PCA model / null (p) |
|---|---|---|
| Before self-training, N=1 | 27.0% / 33.0% (E6 before) | 25.4% / 32.3% (3e-3) |
| Before self-training, N=16 | 13.0% / 11.5% (E6 before) | 13.3% / 11.4% (null better, 1e-14) |
| Self-trained, E3l routes, N=1 | 21.1% / 31.0% (1e-10) | **19.9% / 33.5%** (9e-11) |
| Self-trained, E3l routes, N=16 | 10.6% / 11.0% (0.04) | 11.2% / 10.9% (0.59) |
| Self-trained, fresh routes (E3n), N=1 | 21.3% / 31.3% (4e-10) | 21.1% / 29.9% (3e-10) |
| Self-trained, fresh routes (E3n), N=16 | **10.3% / 11.2%** (2e-6) | 11.6% / 10.8% (null better, 0.04) |
| E6 N=1 | 20.0% / 32.3% (9e-12) | 19.8% / 29.9% (1e-9) |
| E6 N=4 | 13.3% / 15.7% (8e-8) | 13.8% / 15.4% (6e-4) |
| E6 N=16 | 10.4% / 10.9% (3e-3) | 11.3% / 11.1% (0.29) |
| E6 N=64 | 8.8% / 8.8% (0.62) | 9.8% / 9.0% (null better, 7e-6) |
- Per seed, PCA E3l N=16 p = 0.78, 0.20, 0.09; E3n N=16 p = 0.29, 0.11, 0.39; E6 N=64 null better on every seed.
- Variety (300 levels per row, `e6_variety_pca`): copies 0%, variety 0.92-0.94, 1-NNA 0.60-0.64, TPKL 0.36-0.40, nearest
  training IoU median 0.31-0.34. TT (E6 after): copies 0%, variety 0.90-0.94, 1-NNA 0.59-0.64, TPKL 0.38-0.42. Same.
- Reading: self-training helps both versions the same way and they tie at N=1 and N=4. At N >= 16 the TT model keeps a
  small edge over the null that the PCA model does not (PCA ties at N=16 and loses at N=64; TT ties at N=64). This is a
  small difference, not a claim that TT tokens generate better; the paper claim stays "tie on quality, TT is smaller
  (E2: 5.25M numbers at 512 columns vs 12.58M for 128 PCA columns) and scales (E12)".
- Validation loss after self-training rises to 3.9 (from 1.22) for PCA, as it rises for TT (to 2.3): the model moves
  toward its own best levels.

## Task 2: E15 timing protocol, 29 Nov 04:41-05:28 (unattended run)
New `scripts/e15_timing.py` (config `configs/e15_timing.yaml`, run `results/e15_timing/20261129-044125`). Every guarantee
step is timed by `ugen/guarantee_timed.py`, a copy of the guarantee built at import time from the unchanged
`ugen/guarantee_v2.py` source with timers before marker lines (the import fails if a marker is missing);
`tests/test_guarantee_timed.py` checks the copy gives exactly the guarantee's output. Protocol: idle machine, one GPU job,
warm-up and CUDA graphs before timing, each row started below 60 C (it started at 46-58 C), nvidia-smi before and after
each row, 500 levels x 3 repeats per GPU row and for the endless chunk, **100 levels x 3 repeats per CPU row** (shortcut to
fit the run in a morning; per-repeat medians agree within 1%), best of N ranked by real share on 12 CPU workers. Models:
TT = E3l seed 0, PCA = self-trained PCA seed 0 (task 1), chunk = E9 cut-chunk model. Checker ok 100% in every row.

| Row (median / p95 ms) | tokens | decode | guarantee | total |
|---|---|---|---|---|
| TT GPU N=1 | 70.8 / 72.8 | 1.5 / 1.7 | 26.4 / 95.9 | **99.1 / 168.6** |
| PCA GPU N=1 | 70.8 / 72.8 | 0.9 / 1.2 | 23.1 / 93.8 | **95.1 / 166.4** |
| TT GPU best of 16 | 99.2 / 101.6 | 1.8 / 2.0 | 94.4 / 250.4 (pool) | **195.1 / 353.2** |
| PCA GPU best of 16 | 99.0 / 101.5 | 1.2 / 1.5 | 80.5 / 249.0 (pool) | **181.4 / 349.8** |
| TT CPU (2 threads) N=1 | 680.6 / 721.4 | 12.9 / 14.4 | 22.9 / 92.5 | 719.5 / 803.5 |
| PCA CPU N=1 | 672.5 / 694.4 | 5.0 / 5.7 | 22.3 / 105.8 | 700.8 / 783.8 |
| TT CPU best of 16 | 1189 / 1227 | 57.5 / 62.7 | 95.4 / 235.1 | 1346 / 1479 |
| PCA CPU best of 16 | 1158 / 1195 | 20.4 / 22.5 | 73.9 / 296.0 | 1256 / 1476 |
| TT endless chunk, best of 16 (decode includes stitch) | 99.2 / 101.7 | 2.0 / 2.2 | 102.9 / 250.9 | **204.5 / 352.6** |
- Batch of 500 (tokens only): TT 545 levels/s, PCA 548 levels/s; decode of 500 levels 18 ms (TT) / 16 ms (PCA).
- Guarantee steps, median (p95) ms per candidate, TT GPU N=1: route 0.6, cleanup 1.7, repair 0.5, lock 0.0, objects
  1.1, seal 2.4 (40), door drop 1.1, chest re-check 0.8, **dead space 10.2 (49)**, hazard drop 1.2, witness 2.2, checker
  0.1. Dead space is the slowest step and sealing the most variable; the checker replay is negligible.
- Memory: basis TT 5.25M numbers (20.0 MB fp32), PCA 12.58M (48.0 MB). Peak GPU: TT 255 MB (N=1), 369 MB (N=16), 3.78 GB
  (batch 500); PCA 111, 174, 1898 MB; chunk 418 MB. Process RSS 1.2-1.6 GB (includes the training set loaded for the
  quantiser).
- Reading: token sampling dominates (71 ms of 99 ms at N=1); the tokenizer barely matters for time on the GPU. TT and
  PCA time the same (PCA's 128-column sequence ends at the same token as TT's 128 kept tokens). On the CPU the TT decode
  costs 13 ms vs 5 ms because the dense TT basis has 512 columns. The earlier E11 numbers (110 / 237 ms) were on a warm
  GPU; this run is the cool-GPU reference. The batch row heats the GPU from 58 C to 85 C in seconds.
- Found while testing: `fix_dead_space` stops joining regions after a 0.15 s budget, so the guarantee's output can
  depend on CPU speed and load (17 of 30 random-noise cases differed between two runs on a loaded machine). Real and
  generated levels are much faster than noise, so this rarely triggers, but results are not bit-reproducible across
  machines. Not changed (a change would force a full rerun); worth a sentence in the paper or a fixed iteration budget
  before the camera-ready rerun.

## Task 3: E16 environments (caves and towers), 29 Nov 04:10-08:50 (unattended run)
**Generators** (`ugen/generator_env.py`, same voxel format, route and object table; objects placed by the shared
`place_objects`, split out of `generator_v2.make_dungeon_v2` with byte-identical dungeon output, checked by hash):
- *Caves*: 3 to 6 chambers with lumpy outlines on 2 or 3 height tiers, uneven floors (smooth noise height map),
  ceilings 4 to 7 high, joined by winding 1- or 2-wide tunnels that slope between floor heights; no rooms, no STAIR.
- *Towers* (chosen over mazes: it shows the 3D side): 1 or 2 towers of 4 to 7 floors (spacing 4), one straight STAIR
  flight per floor, optional inner wall with a gap, a bridge corridor between two towers; start on the bottom floor,
  goal on the top floor.
- Both reject levels whose route needs more than 32 waypoints (the format's limit), so every level is usable.
- Data: `python -u make_v2_data.py {train 20000, val 1000, test 1000} {caves,towers}` (fixed seeds, `ENV_SEED`).
**Recipe**: E3d + E3l unchanged (base model 8,000 steps from scratch, one round of self-training, 128 detail tokens,
connect, best of N by real share), own TT basis per environment (R=512, fitted in 13 s on the 20,000 training levels),
3 seeds x 100 routes. `scripts/e3_v2.py` got a `data:` option; configs `e16_{caves,towers}_s*`; chain
`scripts/run_task3.sh`; summary `scripts/e16_env.py` (run `e16_env`); timing `configs/e16_timing.yaml` (run
`e16_timing`). Every log ends with "done"; no retries were needed.

| Environment (connect, 300 routes) | N=1 model / null, median (p) | N=16 model / null, median (p) |
|---|---|---|
| Dungeons (E3l, reference) | 21.1% / 31.0% (1e-10) | 10.6% / 11.0% (0.04) |
| Caves, before self-training | 24.5% / 50.1%, med 8.4 / 10.4% (3e-6) | 4.1% / 3.6%, med 3.4 / 3.4% (0.47) |
| **Caves, self-trained** | **22.8% / 55.1%, med 6.1 / 8.9% (2e-10)** | 4.4% / 3.3%, med 2.9 / 3.1% (0.49, tie) |
| Towers, before self-training | 11.5% / 38.3%, med 4.5 / 27.1% (2e-32) | 4.3% / 5.4%, med 2.0 / 3.9% (9e-13) |
| **Towers, self-trained** | **9.5% / 38.3%, med 2.9 / 29.5% (8e-36)** | **3.9% / 4.6%, med 1.9 / 3.6% (3e-14)** |
- Per seed, N=16: caves p = 0.010, 0.38, 0.73 (the model wins on 56% of routes but a few bad routes raise its mean);
  towers p < 1e-4 on every seed.
- Means are heavy-tailed in caves (one seed's null N=1 mean is 85%: random real cave detail can leave almost no open
  cell near the route, so the guarantee changes more cells than the level keeps open). Report medians beside means.
- Playable and checker-verified 100%; floor reachable 100%; doors necessary 117/117 (caves), 232/232 (towers); chests
  reachable 427/427 and 439/439 (best of 16, 3 seeds).

| Measure (`e16_env`) | Dungeons | Caves | Towers |
|---|---|---|---|
| Air fraction; STAIR cells per level | 2.7%; 18 | 5.5%; 0 | 6.4%; 21 |
| Air IoU at 128 TT tokens, dungeon basis | 0.58 | 0.19 | 0.39 |
| Air IoU at 128 TT tokens, own basis | | **0.59** | **0.93** |
| Real test levels through the guarantee: share, checker ok | 0.41%, 100% | 2.18%, 100% | 1.87%, 100% |
| 1-NNA vs real (held-out real / model N=1 / N=16 / null N=16) | 0.49 / 0.59-0.64 (E6) | 0.53 / 0.63 / 0.59 / 0.63 | 0.51 / 0.57 / 0.58 / 0.58 |
| TPKL vs real (model N=1 / N=16 / null N=16) | 0.38-0.42 / 0.24 (E6) | 0.16 / 0.17 / 0.08 | 0.15 / 0.16 / 0.06 |
| Variety (held-out real / model N=16) | 0.95 / 0.90-0.94 | 0.93 / 0.89 | 0.88 / 0.84 |
| Copies of a training level (IoU >= 0.95), model N=1 / N=16 | 0% | 0% / 0% | **0.7% / 2.3%** |

| Timing (task-2 protocol, median ms; p95) | Caves | Towers |
|---|---|---|
| GPU N=1 total (tokens / guarantee) | 87.5 (130); 71.0 / 14.7 | 126.9 (334); 70.8 / 53.9 |
| GPU best of 16 total (guarantee pool) | 151.9 (282); 50.6 | 270.7 (765); 170.0 |
| Batch of 500 | 545 levels/s | 543 levels/s |
| CPU 2 threads, N=1 / best of 16 | 0.72 s / 1.30 s | 0.75 s / 1.44 s |
- Readings: the pipeline carries over unchanged (no guarantee or checker change). The model beats random real detail by
  a wide margin at N=1 in both environments and at N=16 in towers; in caves N=16 is a tie. The dungeon basis does not
  transfer (caves IoU 0.19), so each environment needs its own basis (13 s fit). Realism by 1-NNA is near the null;
  by TPKL the null (real detail) is closer to real tiles, as for dungeons. Towers: 7 of 300 levels at N=16 nearly copy
  a training level (stacked rectangular floors are simple); dungeons and caves 0. Towers cost more guarantee time
  (stairs and sealing), still under 0.3 s for best of 16.
- Not done: PCA versions of the environments ("if time allows"), the optional mixed model with an environment token.
- Grid figures: `results/e16_{caves,towers}_s0/*/gallery_seed0_connect_k128.png` (generated) and
  `results/e16_{caves,towers}_examples.png` (real); viewer files `generated_seed0_connect_k128.npz`.

## Task 4: E17 Dream-Cubed (real human-built levels), 29 Nov 09:14-16:25
Data `data/dreamcubed_f{0..5}_{train,test}.npz` (leave-one-map-out; never commit). Chain `scripts/run_task4.sh`, logs
`results/task4_*.out`, summary `results/e17_summary/` (latest). Runs `e17_tt_f*`, `e17_pca_f*`, `e17_rd_f0`, `e17_timing`.
- Pooled 600 routes, median share model / null: TT N=1 0.61% / 19.2%, N=16 0.00% / 0.15%; PCA N=1 0.06% / 18.7%,
  N=16 0.00% / 0.15%. Per-route wins at N=16: TT 68% / 21% (p 4e-15), PCA 62% / 25% (p 3e-7). Means are heavy-tailed:
  N=1 null mean 5,821-12,758% per fold (corrected 14 Dec: the stored shares are fractions; the cause is the cleanup
  filling open space the route does not touch, see "Correction, 14 Dec" below), and at N=16 the model's mean is
  above the null's (TT 1.17% vs 0.76%) because about 8% of routes still need more than 5% changed. Checker 100%.
- Realism N=16: 1-NNA 0.44-0.70 (real held-out 0.47-0.54), TPKL 0.11-0.21. Near-copies (air IoU >= 0.95 to a training
  chunk) 38-89% per fold, real held-out 29-32%: generated chunks lean to common open shapes.
- Dungeon basis does not transfer (air IoU 0.26-0.28 at 128 tokens; own basis 0.91-0.94).
- E2 fold 0: rank-128 TT 0.38M numbers vs PCA 12.58M at the same IoU (0.931 / 0.930, 128 columns); the pipeline's
  R=512 basis has 5.25M numbers (2.4x smaller than PCA).
- Timing (fold 0, cool GPU) N=1 / N=16 median ms: TT 131 / 428, PCA 112 / 345.
- Two bugs found and fixed: `ugen/e8.py` crashed when a route ends on its start cell (fold 2 PCA stopped in its final
  evaluation; rerun 15:58-16:21); the chain's log check matched "self-training done" and reported that crash as OK (now
  greps `"] done "`). The chain's inline PCA fit lacked `sys.path` (bases had been fitted beforehand; fixed).

## Tasks 5 and 6: E18 real-time endless PC demo and its video, 29 Nov 16:20-17:20
`demo/server.py`, `demo/endless_fps.html`, `demo/e18_report.py`; runs in `results/e18_demo/` (see `docs/RESULTS.md` 6b).
- 30-minute auto walk (`20261129-163100`): 132 chunks, 0 stalls, 165 fps median (min 139), generation 472 ms median
  (p95 643) with the GPU also rendering, request to mesh 497 ms, 100% playable, every chunk reloads exactly.
- Storage per chunk (one zlib blob: tokens, route, objects, guarantee diff with delta-coded indices): 310 bytes median,
  vs 465 for the same blob with voxels and 32,768 raw. A first version with plain npz files was 1.9 KB (larger than
  compressed voxels), hence the blob.
- Video run (`20261129-170458`): 160 s at 1080p60 recorded from the page (canvas plus HUD drawn on a 2D canvas),
  walk-back of 7 chunks; 0 stalls; disk rebuild 17 ms median (10 chunks). `demo_e18.mp4` (68 MB, not in git).
- Bugs found and fixed while testing: floors lit as ceilings (face winding), HUD missing from the recording, stall
  count at chunk borders, per-chunk metadata written over the stored blob (file name still built from ".npz"; the
  30-minute run's files are unusable, its sizes and reload checks were taken before the overwrite), report waited on
  chunks not yet generated.

## Generation video (main demo video), 29 Nov 17:40-18:30
Nikhil asked for a video of the generation instead of play. `demo/gen_video_data.py` exports one real run of the final
model (E3l seed 0, synthetic dungeons; seed 2, candidate 11 of 16): route and object table as written, the model's own
detail codes decoded with only the first k tokens (k = 1..32, then every 4 to 128; open-space score shown as blobs, not
the finished level re-encoded as the 3D viewer's blob stage does), the 16 candidates' raw floors and shares (9.5% to
48.8%), the guarantee's changes (109 carved, 5 filled) and the final level in the viewer's tile style.
`demo/gen_video.html` plays it as 7 captioned stages and records itself (84 s, 1080p60):
`results/gen_video/20261129-181837/generation_video.mp4` (34 MB) and a 720p copy (4 MB); not in git.

## Correction, 14 Dec: Dream-Cubed shares and four unsupported explanations
- The E17 shares in `metrics.json` are fractions. Earlier notes read them as percentages (100x too small) for the means:
  real held-out levels 38-144% per fold (not 0.38-1.44%), N=1 null 5,821-12,758%, N=1 model 30-741% (TT). Medians,
  per-route wins and N=16 means were right. `docs/RESULTS.md` 7c is corrected.
- Cause, checked on the 600 real held-out levels (100 per fold) rerun through the guarantee: the connect cleanup's prune
  fills every open region the route does not touch. 66 of 600 levels go above 100%; on those, 1,147,240 cells were
  filled and 1,169 dug. Worst level (fold 2, test 73): 26,218 of 26,492 open cells filled, 304 left open, share 86.3
  (8,634%). The earlier "near-solid rock" explanation was wrong (digging alone cannot pass 100%).
- Pooled median for real held-out levels: 17.5% (100 of 600 need no change).
- Also corrected: "33x smaller" holds only for a rank-128 TT basis (pipeline basis 2.4x); the near-copy reason for real
  held-out chunks (overlap) cannot apply across maps; "slower because the GPU also renders" was not tested; the
  generation video skips seeds until a route has a key-door pair and shows no chest.

## 14 Dec: framing of the E19 baselines and the on/off-route split
- Decision: frame retrieval and random raw levels as copy baselines (300/300 raw copies, ours 0); no best-of-N rerun
  of the baselines; no Doom dataset.
- New `scripts/e19_split.py` splits repair per 100 open cells into edits on the requested route cells and edits
  elsewhere (they add up to the total). Added after seeing the CPU pilot, before the GPU run: secondary analysis.
- CPU pilot (`results/route_study_v1`): ours 23.28 = 14.11 on route + 9.16 away; retrieval 8.61 = 6.75 + 1.86; random
  raw 23.99 = 14.53 + 9.46 (median away 0.37 vs ours 4.36). Retrieval wins mostly on route cells. Table in RESULTS 7d.
- Correction to a chat table: `lock_edits` is a separate ablation (route carved into the raw grid), not part of the
  repair; do not report it as the on-route share.

## 15 Dec: E19 GPU run finished (full-size World-GAN)
- `results/e19_v2` (metrics.json, rows.csv), all 14 methods x 3 seeds, 4,200 rows; table in RESULTS 7d.
- Ours 25.27 per 100 cells; full World-GAN 61.95 (reduced CPU version 123.01); WFC with route 56.98. Ours beats every
  non-copy method (p <= 2e-13).
- Change from the CPU pilot: random raw real levels 23.63 now beat ours (+1.65, ours worse on 187/300 pairs, p = 2e-5);
  CPU pilot was a tie (23.28 vs 23.99). Our mean is within the seed spread (22.1 to 27.9). No tie claim over random raw.

## 15 Dec: designer model (E20) on the GPU and the designer demo
- `e20_controls.py --evaluate` on CUDA reproduces Tarun's saved metrics exactly (`results/e20_eval_gpu.json`).
- GPU retrain (`results/e20_gpu`, same settings: 8,192 train, 512 test, 2,400 steps, seed 20) matches the CPU model
  within 0.002 floor IoU (matched: IoU 0.942, height error 0.460).
- Controls with little or no effect when shifted alone: openness, branches and winding (IoU and height error stay at
  the matched values), symmetry only slightly (IoU 0.933 vs 0.942). Environment, shape, room, rise, hazards and locks
  do change the output. Tell Tarun before the paper claims every slider works.
- Designer demo (`server.py --design`, launch entry "designer", port 8768): Citadel 64³ built and both paths checked
  (165 / 175 steps, 5.5 s); Grotto rebuilt with the same floor plan and a different look, no console errors.

## 15 Dec: E19 baselines on Dream-Cubed (no World-GAN)
- `data/dreamcubed_raw/e19` (not for git), 13 methods x 6 folds x 100 routes, about 2.5 h on the GPU. Table in RESULTS 7e.
- Per route ours beats every method, including retrieval (342/209, p = 2e-7) and the real level (389/157, p = 2e-20);
  lowest median (1.99 per 100 cells). On the mean, retrieval 57.6, real level 87.7 and ours before self-training 89.9
  are lower than ours 154.4: a few huge fills away from the route dominate the mean.
