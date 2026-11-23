#!/bin/bash
cd "$(dirname "$0")"
until grep -qE "done D:|Traceback" ../results/e12_stdout.txt 2>/dev/null; do sleep 30; done
for s in 0 1 2; do python -u e3_v2.py ../configs/e8_objects_s$s.yaml > ../results/e8_s${s}_stdout.txt 2>&1; done
echo ALLDONE
