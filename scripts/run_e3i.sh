#!/bin/bash
cd "$(dirname "$0")"
until grep -qE "done D:|Traceback" ../results/e3h_s2_stdout.txt 2>/dev/null; do sleep 20; done
for s in 0 1 2; do
  python -u e3_v2.py ../configs/e3i_share_s$s.yaml > ../results/e3i_s${s}_stdout.txt 2>&1
done
echo ALLDONE
