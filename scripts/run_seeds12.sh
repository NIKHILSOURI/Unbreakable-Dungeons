#!/bin/bash
# E3d for seeds 1-2, then self-training (E3e) loading those models
set -e
cd "$(dirname "$0")"
python -u e3_v2.py ../configs/e3d_m512_s12.yaml > ../results/e3d_s12_stdout.txt 2>&1
D=$(ls -td ../results/e3d_m512/*/ | head -1); D=$(cd "$D" && pwd -W)
sed "s/^seeds: \[0\]/seeds: [1, 2]/; s#^load: .*#load: $D/model_seed{seed}.pt#" ../configs/e3e_selftrain.yaml > ../configs/e3e_selftrain_s12.yaml
grep -E "^(seeds|load)" ../configs/e3e_selftrain_s12.yaml
python -u e3_v2.py ../configs/e3e_selftrain_s12.yaml > ../results/e3e_s12_stdout.txt 2>&1
echo ALL DONE
