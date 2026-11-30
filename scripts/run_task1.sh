#!/bin/bash
# Task 1 chain: PCA self-train (3 seeds), then E3n-style and E6-style evals of the self-trained PCA models, then variety.
cd "$(dirname "$0")"
cool() { while t=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits); [ "$t" -gt 75 ]; do echo "cooling $t C"; sleep 60; done; }
step() {  # run a config, rerun once if the log has no "done" (silent stop on a hot GPU)
  for try in 1 2; do cool; python -u e3_v2.py ../configs/$1.yaml > ../results/task1_$1.out 2>&1
    grep -q "done" ../results/task1_$1.out && { echo "OK $1"; return; }; echo "RETRY $1"; done; echo "FAILED $1"; }
for s in 0 1 2; do step pca_selftrain_s$s; done
for s in 0 1 2; do
  m=$(ls -d ../results/pca_selftrain_s$s/*/ | tail -1)model_seed${s}_selftrain.pt; m=${m#../}
  for kind in e3n e6; do
    f=../configs/pca_${kind}_s$s.yaml; [ $kind = e6 ] && f=../configs/e6_bestofn_pca_s$s.yaml
    sed -e "s/^exp: .*/exp: $(basename $f .yaml)/" -e "/^load:/d" -e "/^eval_before/d" -e "/^selftrain:/d" -e "/^evals:/,\$d" ../configs/pca_selftrain_s$s.yaml > $f
    echo "load_map: {$s: \"$m\"}" >> $f
    if [ $kind = e3n ]; then echo "route_offset: 50000" >> $f
      echo "evals: [{name: connect_k128, select: share, keep: 128, cleanup: {specks: true, debris: true, prune: true, connect: true}}]" >> $f
    else sed -i "s/^Ns: .*/Ns: [1, 4, 16, 64]/" $f
      echo "evals: [{name: connect_k128, select: share, keep: 128, save_levels: true, e8: true, cleanup: {specks: true, debris: true, prune: true, connect: true}}]" >> $f; fi
    step $(basename $f .yaml)
  done
done
cool; python -u e6_variety.py pca > ../results/task1_variety.out 2>&1; grep -q done ../results/task1_variety.out && echo "OK variety" || echo "FAILED variety"
echo "TASK1 ALL DONE"
