#!/bin/bash
cd "$(dirname "$0")"
for s in 0 1 2; do sed "s/e3m_fresh_s$s/e3n_fresh_deadspace_s$s/" ../configs/e3m_fresh_s$s.yaml > ../configs/e3n_fresh_deadspace_s$s.yaml; python -u e3_v2.py ../configs/e3n_fresh_deadspace_s$s.yaml > ../results/e3n_s${s}_stdout.txt 2>&1; done
echo ALLDONE
