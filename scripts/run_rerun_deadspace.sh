#!/bin/bash
# Rerun every experiment that uses the guarantee, after the dead-space fix (23 Nov). Progress: results/rerun_progress.txt
cd "$(dirname "$0")"
P=../results/rerun_progress.txt; L=../results/rerun_logs; mkdir -p $L
step(){ echo "$(date '+%H:%M:%S') start $1" >> $P; shift; "$@"; echo "$(date '+%H:%M:%S') end   exit $?" >> $P; }
M0=../results/e3l_keep_selftrain_s0/20261122-213321/model_seed0_selftrain.pt
ML=../results/e9_chunks_long/20261123-115403/model_chunk.pt
step "E11 speed GPU" bash -c "python -u speed_v3.py $M0 500 128 > $L/speed_v3.txt 2>&1"
step "E11 speed CPU" bash -c "python -u e11_cpu.py $M0 20 > $L/e11_cpu.txt 2>&1"
for s in 0 1 2; do step "E3l eval s$s" bash -c "python -u e3_v2.py ../configs/e3l_eval_s$s.yaml > $L/e3l_eval_s$s.txt 2>&1"; done
for s in 0 1 2; do step "E3i eval s$s" bash -c "python -u e3_v2.py ../configs/e3i_eval_s$s.yaml > $L/e3i_eval_s$s.txt 2>&1"; done
for s in 0 1 2; do step "E8 s$s" bash -c "python -u e3_v2.py ../configs/e8_objects_s$s.yaml > $L/e8_s$s.txt 2>&1"; done
for s in 0 1 2; do for st in before after; do step "E6 $st s$s" bash -c "python -u e3_v2.py ../configs/e6_bestofn_${st}_s$s.yaml > $L/e6_${st}_s$s.txt 2>&1"; done; done
step "E2" bash -c "python -u e2_rd.py ../configs/e2_rd.yaml > $L/e2.txt 2>&1"
step "E5" bash -c "python -u e5_ladder.py ../configs/e5_ladder.yaml > $L/e5.txt 2>&1"
for s in 0 1 2; do step "E4 s$s" bash -c "python -u e3_v2.py ../configs/e4_steps_s$s.yaml > $L/e4_s$s.txt 2>&1"; done
step "E9 depth" bash -c "python -u e9_depth.py $ML 100 chunklong > $L/e9_depth.txt 2>&1"
step "E9 chains" bash -c "python -u e9_endless.py $ML 20 100 chunk > $L/e9_endless.txt 2>&1"
step "E9 seams" bash -c "python -u e9_seams.py > $L/e9_seams.txt 2>&1"
step "E6 variety" bash -c "python -u e6_variety.py > $L/e6_variety.txt 2>&1"
step "E7 fuzz 100k" bash -c "python -u e7_fuzz.py 100000 12 > $L/e7.txt 2>&1"
step "Figures" bash -c "python -u make_figures.py > $L/figures.txt 2>&1"
echo "$(date '+%H:%M:%S') ALLDONE" >> $P
