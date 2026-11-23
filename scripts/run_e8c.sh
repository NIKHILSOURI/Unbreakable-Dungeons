#!/bin/bash
cd "$(dirname "$0")"
for s in 0 1 2; do python -u e3_v2.py ../configs/e8_objects_s$s.yaml > ../results/e8v4_s${s}_stdout.txt 2>&1; done
python -u e7_fuzz.py 20000 12 > ../results/e7v4_stdout.txt 2>&1
echo ALLDONE
