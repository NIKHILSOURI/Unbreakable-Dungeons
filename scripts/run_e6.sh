#!/bin/bash
cd "$(dirname "$0")"
until grep -qE "done D:|Traceback" ../results/e2_stdout.txt 2>/dev/null; do sleep 20; done
for s in 0 1 2; do for st in before after; do
  python -u e3_v2.py ../configs/e6_bestofn_${st}_s$s.yaml > ../results/e6_${st}_s${s}_stdout.txt 2>&1
  grep -E "paired|Traceback|Error" ../results/e6_${st}_s${s}_stdout.txt | grep -v dumps | cut -c1-200
done; done
echo ALLDONE
