#!/bin/bash
# Train and evaluate the four variants of the paper, one after another.
# Usage: run_all.sh <out dir> [runner]   (runner: a wrapper such as a memory-capped launcher; default: python)
set -u
out=${1:?out dir}; runner=${2:-python}
data=$(cd "$(dirname "$0")/../.." && pwd)/data
common="--out $out --data $data --channels 64 --steps 4 --batch 128 --epochs 20 --seed 0"
declare -A flags=(
  [baseline]=""
  [penalty]="--penalty 0.1 --gamma 0.8"
  [truncate]="--truncate 0.5"
  [both]="--penalty 0.1 --gamma 0.8 --truncate 0.5"
)
for name in baseline penalty truncate both; do
  $runner train.py --name $name $common ${flags[$name]} || echo "TRAIN FAILED: $name"
  $runner evaluate.py --name $name --out $out --data $data --channels 64 --steps 4 || echo "EVAL FAILED: $name"
done
echo ALL DONE
