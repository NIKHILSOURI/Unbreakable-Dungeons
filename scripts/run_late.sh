#!/bin/bash
cd "$(dirname "$0")"
until grep -qE "done D:|Traceback" ../results/e4_s2_stdout.txt 2>/dev/null; do sleep 30; done
python -u e9_endless.py "../results/e3l_keep_selftrain_s0/20261122-213321/model_seed0_selftrain.pt" 20 100 > ../results/e9_stdout.txt 2>&1
python -u speed_v3.py "../results/e3l_keep_selftrain_s0/20261122-213321/model_seed0_selftrain.pt" 500 128 > ../results/e11_gpu_stdout.txt 2>&1
python -u e12_scaling.py 2000 100 16,32,64,128 > ../results/e12_stdout.txt 2>&1
echo ALLDONE
