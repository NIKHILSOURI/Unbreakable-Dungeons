# e3i_share: seeds [0, 1, 2]

## Before self-training

| Condition | Model | Null | Model better on (routes) | Per-seed p | Pooled p (all routes) |
|---|---|---|---|---|---|
| plain_share N=1 | 14.6% ± 0.6% | 12.8% ± 0.9% | 45% | 0.0391, 0.115, 0.554 | 0.013, n=300 (null lower) |
| plain_share N=16 | 7.5% ± 0.4% | 7.6% ± 0.5% | 51% | 0.621, 0.181, 0.964 | 0.6, n=300 (model lower) |
| connect_share N=1 | 28.1% ± 0.9% | 29.6% ± 0.2% | 40% | 0.77, 0.0982, 0.339 | 0.21, n=300 (model lower) |
| connect_share N=16 | 14.6% ± 0.4% | 10.6% ± 0.4% | 13% | 2.23e-14, 6.6e-14, 6.47e-16 | 4.4e-41, n=300 (null lower) |

## After self-training

| Condition | Model | Null | Model better on (routes) | Per-seed p | Pooled p (all routes) |
|---|---|---|---|---|---|
| plain_share N=1 | 10.6% ± 0.6% | 12.1% ± 1.0% | 61% | 0.00953, 0.0014, 0.201 | 2.7e-05, n=300 (model lower) |
| plain_share N=16 | 6.4% ± 0.3% | 7.2% ± 0.5% | 63% | 0.0011, 3.07e-06, 0.013 | 8.6e-10, n=300 (model lower) |
| connect_share N=1 | 20.5% ± 0.4% | 28.0% ± 2.6% | 54% | 0.00558, 8.37e-05, 0.915 | 0.00014, n=300 (model lower) |
| connect_share N=16 | 11.9% ± 0.1% | 10.2% ± 0.4% | 29% | 9.79e-06, 0.000383, 1.46e-07 | 2e-14, n=300 (null lower) |

## Quality (model, best of 16) and self-training

- seed 0 base_plain_share: pockets 19.97, feature gap 56.2, reachable 0.61
- seed 0 self-trained plain_share: pockets 17.55, feature gap 49.0, reachable 0.63
- seed 0 base_connect_share: pockets 3.20, feature gap 9.1, reachable 0.76
- seed 0 self-trained connect_share: pockets 2.90, feature gap 8.4, reachable 0.76
- seed 0 self-train: kept 801 of 1600, threshold 0.143, 8.9 min
- seed 1 base_plain_share: pockets 18.08, feature gap 50.5, reachable 0.66
- seed 1 self-trained plain_share: pockets 17.63, feature gap 49.0, reachable 0.66
- seed 1 base_connect_share: pockets 2.38, feature gap 6.9, reachable 0.79
- seed 1 self-trained connect_share: pockets 2.70, feature gap 7.7, reachable 0.80
- seed 1 self-train: kept 800 of 1600, threshold 0.142, 8.8 min
- seed 2 base_plain_share: pockets 21.45, feature gap 60.5, reachable 0.58
- seed 2 self-trained plain_share: pockets 18.40, feature gap 51.2, reachable 0.61
- seed 2 base_connect_share: pockets 2.90, feature gap 8.2, reachable 0.76
- seed 2 self-trained connect_share: pockets 2.93, feature gap 8.3, reachable 0.73
- seed 2 self-train: kept 800 of 1600, threshold 0.139, 8.7 min
