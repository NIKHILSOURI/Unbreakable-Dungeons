#!/bin/bash
cd "$(dirname "$0")"
for s in 0 1 2; do
  python -u e3_v2.py ../configs/e3h_fixed_s$s.yaml > ../results/e3h_s${s}_stdout.txt 2>&1
done
echo ALLDONE
