#!/bin/bash
cd "$(dirname "$0")"
until grep -qE "done D:|Traceback" ../results/e5_stdout.txt 2>/dev/null; do sleep 20; done
for s in 0 1 2; do
  python -u e3_v2.py ../configs/e4_steps_s$s.yaml > ../results/e4_s${s}_stdout.txt 2>&1
  grep -E "checkpoint|connect_k128 \{|Traceback" ../results/e4_s${s}_stdout.txt | cut -c1-160
done
echo ALLDONE
