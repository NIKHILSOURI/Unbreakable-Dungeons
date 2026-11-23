#!/bin/bash
cd "$(dirname "$0")"
(cd .. && python -m pytest -q tests 2>&1 | tail -n 1) > ../results/deadspace_tests.txt
python -u e7_fuzz.py 20000 12 > ../results/e7v5_stdout.txt 2>&1
for s in 0 1 2; do python -u e3_v2.py ../configs/e3n_fresh_deadspace_s$s.yaml > ../results/e3n_s${s}_stdout.txt 2>&1; done
python -u show_one.py 2 > ../results/show_one_stdout.txt 2>&1
echo ALLDONE
