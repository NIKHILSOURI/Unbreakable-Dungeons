#!/bin/bash
cd "$(dirname "$0")"
for s in 0 1 2; do
  python -u e3_v2.py ../configs/e3l_keep_selftrain_s$s.yaml > ../results/e3l_s${s}_stdout.txt 2>&1
  grep -E "paired|self-training done|Traceback|Error" ../results/e3l_s${s}_stdout.txt | grep -v dumps
done
echo ALLDONE
