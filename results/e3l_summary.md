# e3l_keep_selftrain: seeds [0, 1, 2]

## Before self-training

| Condition | Model | Null | Model better on (routes) | Per-seed p | Pooled p (all routes) |
|---|---|---|---|---|---|
| plain_k128 N=1 | 19.0% ± 0.9% | 12.8% ± 0.9% | 31% | 1.07e-06, 1.05e-06, 3.27e-05 | 6.3e-16, n=300 (null lower) |
| plain_k128 N=16 | 8.7% ± 0.4% | 7.6% ± 0.5% | 33% | 3.13e-06, 0.00206, 2.9e-05 | 6.8e-12, n=300 (null lower) |
| connect_k128 N=1 | 24.4% ± 1.0% | 29.6% ± 0.2% | 52% | 0.0443, 0.984, 0.0989 | 0.045, n=300 (model lower) |
| connect_k128 N=16 | 11.7% ± 0.4% | 10.6% ± 0.4% | 37% | 6.95e-05, 0.0159, 0.00547 | 1.5e-07, n=300 (null lower) |

## After self-training

| Condition | Model | Null | Model better on (routes) | Per-seed p | Pooled p (all routes) |
|---|---|---|---|---|---|
| plain_k128 N=1 | 13.6% ± 0.3% | 11.7% ± 0.5% | 46% | 0.0283, 0.085, 0.66 | 0.012, n=300 (null lower) |
| plain_k128 N=16 | 6.9% ± 0.1% | 6.9% ± 0.1% | 47% | 0.63, 0.194, 0.762 | 0.23, n=300 (null lower) |
| connect_k128 N=1 | 18.1% ± 0.5% | 28.6% ± 1.7% | 64% | 7.57e-05, 7.25e-05, 3.92e-05 | 4.2e-12, n=300 (model lower) |
| connect_k128 N=16 | 9.2% ± 0.2% | 10.0% ± 0.1% | 61% | 0.018, 0.019, 0.0018 | 6.5e-06, n=300 (model lower) |

## Quality (model, best of 16) and self-training

- seed 0 base_plain_k128: pockets 5.58, feature gap 13.7, reachable 0.67
- seed 0 self-trained plain_k128: pockets 5.07, feature gap 12.3, reachable 0.66
- seed 0 base_connect_k128: pockets 2.43, feature gap 5.1, reachable 0.75
- seed 0 self-trained connect_k128: pockets 2.18, feature gap 4.4, reachable 0.77
- seed 0 self-train: kept 800 of 1600, threshold 0.114, 11.9 min
- seed 1 base_plain_k128: pockets 5.57, feature gap 13.6, reachable 0.72
- seed 1 self-trained plain_k128: pockets 5.45, feature gap 13.3, reachable 0.68
- seed 1 base_connect_k128: pockets 1.92, feature gap 3.5, reachable 0.84
- seed 1 self-trained connect_k128: pockets 2.45, feature gap 5.2, reachable 0.74
- seed 1 self-train: kept 800 of 1600, threshold 0.113, 10.9 min
- seed 2 base_plain_k128: pockets 6.02, feature gap 15.0, reachable 0.67
- seed 2 self-trained plain_k128: pockets 5.00, feature gap 12.0, reachable 0.76
- seed 2 base_connect_k128: pockets 2.28, feature gap 4.6, reachable 0.79
- seed 2 self-trained connect_k128: pockets 2.13, feature gap 4.1, reachable 0.82
- seed 2 self-train: kept 800 of 1600, threshold 0.110, 9.4 min
