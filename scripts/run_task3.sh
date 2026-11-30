#!/bin/bash
# Task 3 chain (E16): caves and towers, 3 seeds each (base + self-train + eval), then the summary and the timing rows.
cd "$(dirname "$0")"
cool() { while t=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits); [ "$t" -gt 75 ]; do echo "cooling $t C"; sleep 60; done; }
step() {  # rerun once if the log has no "done" (silent stop on a hot GPU)
  for try in 1 2; do cool; python -u e3_v2.py ../configs/$1.yaml > ../results/task3_$1.out 2>&1
    grep -q "done" ../results/task3_$1.out && { echo "OK $1"; return; }; echo "RETRY $1"; done; echo "FAILED $1"; }
for env in caves towers; do for s in 0 1 2; do step e16_${env}_s$s; done; done
cool; python -u e16_env.py caves towers > ../results/task3_env.out 2>&1; grep -q done ../results/task3_env.out && echo "OK env" || echo "FAILED env"
m() { ls -d ../results/e16_$1_s0/*/ | tail -1 | sed 's#^\.\./##'; }
cat > ../configs/e16_timing.yaml <<EOC
# E16 timing rows (task-2 protocol) for the environment models, seed 0.
exp: e16_timing
n_levels: 500
repeats: 3
cpu_levels: 100
cpu_repeats: 3
cpu_workers: 12
start_below_C: 60
max_wait_min: 20
versions:
  - {name: caves, data: caves, basis: data/basis_caves_R512_M512.pt, model: $(m caves)model_seed0_selftrain.pt}
  - {name: towers, data: towers, basis: data/basis_towers_R512_M512.pt, model: $(m towers)model_seed0_selftrain.pt}
EOC
cool; python -u e15_timing.py ../configs/e16_timing.yaml > ../results/task3_timing.out 2>&1; grep -q done ../results/task3_timing.out && echo "OK timing" || echo "FAILED timing"
echo "TASK3 ALL DONE"
