#!/bin/bash
cd "$(dirname "$0")"
until grep -qE "done D:|Traceback" ../results/e6_after_s2_stdout.txt 2>/dev/null; do sleep 20; done
python -u e5_ladder.py ../configs/e5_ladder.yaml > ../results/e5_stdout.txt 2>&1
grep -E "seed [0-2] \{|trained in|Traceback|done D:" ../results/e5_stdout.txt | cut -c1-200
echo ALLDONE
