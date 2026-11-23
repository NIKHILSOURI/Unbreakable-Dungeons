#!/bin/bash
cd "$(dirname "$0")"
for s in 0 1 2; do python -u e3_v2.py ../configs/e8_objects_s$s.yaml > ../results/e8v2_s${s}_stdout.txt 2>&1; done
for s in 0 1 2; do python -u e3_v2.py ../configs/e3m_fresh_s$s.yaml > ../results/e3m_s${s}_stdout.txt 2>&1; done
python -u e7_fuzz.py 20000 12 > ../results/e7v2_stdout.txt 2>&1
echo ALLDONE
