#!/bin/bash
# Minimal residual smoother with and without truncation training, three seeds, trained and evaluated
# like the Jacobi variants of run_all.sh. Usage: run_mr.sh <out dir> [runner]
set -u
out=${1:?out dir}; runner=${2:-python}
data=$(cd "$(dirname "$0")/../.." && pwd)/data
declare -A flags=([mr]="" [mr_truncate]="--truncate 0.5")
for seed in 0 1 2; do
  for name in mr_truncate mr; do
    dir=$out/seed$seed
    common="--out $dir --data $data --channels 64 --steps 4 --smoother minimal_residual"
    $runner train.py --name $name $common --batch 128 --epochs 20 --seed $seed ${flags[$name]} || echo "TRAIN FAILED: $name seed $seed"
    $runner evaluate.py --name $name $common || echo "EVAL FAILED: $name seed $seed"
  done
done
echo ALL DONE
