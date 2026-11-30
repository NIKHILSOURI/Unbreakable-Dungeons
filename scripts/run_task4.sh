#!/bin/bash
# Task 4 chain (E17, Dream-Cubed): per fold a PCA basis (128 columns, 4,000 training levels), then the TT and the PCA
# version (base + self-train + eval, seed 0), then E2 rate-distortion on fold 0, the timing rows and the summary.
# Data first: python -u make_dreamcubed_data.py 1500
cd "$(dirname "$0")"
cool() { while t=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits); [ "$t" -gt 75 ]; do echo "cooling $t C"; sleep 60; done; }
step() {  # rerun once if the log has no "done" (silent stop on a hot GPU)
  for try in 1 2; do cool; python -u $2 ../configs/$1.yaml > ../results/task4_$1.out 2>&1
    grep -q "] done " ../results/task4_$1.out && { echo "OK $1"; return; }; echo "RETRY $1"; done; echo "FAILED $1"; }
for k in 0 1 2 3 4 5; do
  f=../data/basis_dreamcubed_f${k}_pca128.pt
  [ -f $f ] || python -u -c "
import sys; sys.path.insert(0, '..'); import numpy as np, torch; from ugen.qtt import PCABasis
G = dict(np.load('../data/dreamcubed_f${k}_train.npz', allow_pickle=True))['G']
idx = np.sort(np.random.default_rng(0).choice(len(G), min(4000, len(G)), replace=False))
torch.save(PCABasis.fit(G[idx], 32, 128).L().cpu(), '$f'); print('pca basis f${k}')" && echo "OK pca basis f$k"
  step e17_tt_f$k e3_v2.py
  step e17_pca_f$k e3_v2.py
done
step e17_rd_f0 e2_rd.py
m() { ls -d ../results/$1/*/ | tail -1 | sed 's#^\.\./##'; }
cat > ../configs/e17_timing.yaml <<EOC
# E17 timing rows (task-2 protocol) for the Dream-Cubed fold-0 models, TT and PCA.
exp: e17_timing
n_levels: 500
repeats: 3
cpu_levels: 100
cpu_repeats: 3
cpu_workers: 12
start_below_C: 60
max_wait_min: 20
versions:
  - {name: dreamcubed_TT, data: dreamcubed_f0, basis: data/basis_dreamcubed_f0_R512_M512.pt, model: $(m e17_tt_f0)model_seed0_selftrain.pt}
  - {name: dreamcubed_PCA, data: dreamcubed_f0, tokenizer: pca, pca_basis: data/basis_dreamcubed_f0_pca128.pt, M: 128, model: $(m e17_pca_f0)model_seed0_selftrain.pt}
EOC
step e17_timing e15_timing.py
cool; python -u e17_summary.py > ../results/task4_summary.out 2>&1; grep -q "] done " ../results/task4_summary.out && echo "OK summary" || echo "FAILED summary"
echo "TASK4 ALL DONE"
