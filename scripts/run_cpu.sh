#!/bin/bash
cd "$(dirname "$0")"
until grep -qE "done D:|Traceback" ../results/e8_s2_stdout.txt 2>/dev/null; do sleep 30; done
CUDA_VISIBLE_DEVICES= python -u e11_cpu.py "../results/e3l_keep_selftrain_s0/20261122-213321/model_seed0_selftrain.pt" 20 > ../results/e11_cpu_stdout.txt 2>&1
python -u make_figures.py > ../results/figures_stdout.txt 2>&1
echo ALLDONE
