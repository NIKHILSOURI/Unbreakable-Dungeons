#!/bin/bash
cd "$(dirname "$0")"
python -u e9_chunks.py 6000 long > ../results/e9_chunks_long_stdout.txt 2>&1
M=$(ls -t ../results/e9_chunks_long/*/model_chunk.pt | head -n 1)
python -u e9_depth.py "$M" 100 chunklong > ../results/e9_depth_long_stdout.txt 2>&1
python -u e9_endless.py "$M" 20 100 chunk > ../results/e9_endless_long_stdout.txt 2>&1
echo ALLDONE
