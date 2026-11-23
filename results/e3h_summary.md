# e3h_fixed: seeds [0, 1, 2]

## Before self-training

| Condition | Model | Null | Model better on (routes) | Per-seed p | Pooled p (all routes) |
|---|---|---|---|---|---|
| plain N=1 | 14.6% ± 0.6% | 12.8% ± 0.9% | 45% | 0.0391, 0.115, 0.554 | 0.013, n=300 (null lower) |
| plain N=16 | 9.0% ± 0.2% | 9.4% ± 0.5% | 56% | 0.723, 0.0113, 0.477 | 0.083, n=300 (model lower) |
| connect N=1 | 28.1% ± 0.9% | 29.6% ± 0.2% | 40% | 0.77, 0.0982, 0.339 | 0.21, n=300 (model lower) |
| connect N=16 | 19.1% ± 0.3% | 17.6% ± 1.3% | 25% | 3.1e-08, 0.000734, 0.0151 | 7.3e-11, n=300 (null lower) |

## After self-training

| Condition | Model | Null | Model better on (routes) | Per-seed p | Pooled p (all routes) |
|---|---|---|---|---|---|
| plain N=1 | 10.9% ± 0.4% | 11.5% ± 0.6% | 57% | 0.411, 0.0381, 0.137 | 0.01, n=300 (model lower) |
| plain N=16 | 7.7% ± 0.2% | 9.0% ± 0.5% | 64% | 0.000111, 3.69e-06, 0.00206 | 1.2e-11, n=300 (model lower) |
| connect N=1 | 21.4% ± 0.6% | 27.2% ± 2.6% | 49% | 0.643, 0.00502, 0.124 | 0.02, n=300 (model lower) |
| connect N=16 | 16.7% ± 0.4% | 15.0% ± 0.9% | 30% | 1.33e-07, 0.0175, 0.000477 | 9.9e-11, n=300 (null lower) |

## Quality (model, best of 16) and self-training

- seed 0 base_plain: pockets 18.65, feature gap 53.3, reachable 0.61
- seed 0 self-trained plain: pockets 19.10, feature gap 54.2, reachable 0.63
- seed 0 base_connect: pockets 2.80, feature gap 8.1, reachable 0.77
- seed 0 self-trained connect: pockets 2.98, feature gap 8.6, reachable 0.73
- seed 0 self-train: kept 800 of 1600, threshold 0.474, 7.5 min
- seed 1 base_plain: pockets 18.30, feature gap 52.1, reachable 0.69
- seed 1 self-trained plain: pockets 17.62, feature gap 49.9, reachable 0.64
- seed 1 base_connect: pockets 2.15, feature gap 6.2, reachable 0.83
- seed 1 self-trained connect: pockets 2.73, feature gap 7.8, reachable 0.76
- seed 1 self-train: kept 800 of 1600, threshold 0.470, 17.2 min
- seed 2 base_plain: pockets 17.70, feature gap 50.5, reachable 0.63
- seed 2 self-trained plain: pockets 18.00, feature gap 51.2, reachable 0.66
- seed 2 base_connect: pockets 2.78, feature gap 7.9, reachable 0.75
- seed 2 self-trained connect: pockets 2.68, feature gap 7.6, reachable 0.79
- seed 2 self-train: kept 801 of 1600, threshold 0.471, 7.7 min
