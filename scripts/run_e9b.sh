#!/bin/bash
cd "$(dirname "$0")"
until grep -qE "done D:|Traceback" ../results/e9_chunks_stdout.txt; do sleep 15; done
M=$(ls -t ../results/e9_chunks/*/model_chunk.pt | head -n 1)
python -u e9_depth.py "$M" 100 > ../results/e9_depth_stdout.txt 2>&1
python -u e9_endless.py "$M" 20 100 chunk > ../results/e9_endless_chunk_stdout.txt 2>&1
echo ALLDONE
