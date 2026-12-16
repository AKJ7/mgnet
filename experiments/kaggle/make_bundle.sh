#!/bin/bash
# Pack the code the Kaggle notebook needs into dist/mgnet-kaggle.zip, to upload as a (private) Kaggle dataset.
# Only code: no data, checkpoints or results.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
stage=$(mktemp -d)
dest="$stage/mgnet-kaggle"
mkdir -p "$dest/src/mgnet" "$dest/experiments/residual_stopping" "$dest/experiments/smoothers"
cp "$root"/src/mgnet/*.py "$dest/src/mgnet/"
cp "$root"/experiments/residual_stopping/{adaptive,common,train,evaluate}.py "$dest/experiments/residual_stopping/"
cp "$root"/experiments/smoothers/*.py "$dest/experiments/smoothers/"
{
  echo "commit: $(git -C "$root" rev-parse --short HEAD 2>/dev/null || echo unknown)"
  echo "uncommitted changes: $(git -C "$root" status --porcelain 2>/dev/null | wc -l) files"
  echo "built: $(date -Iseconds)"
} > "$dest/VERSION"
mkdir -p "$root/dist"
rm -f "$root/dist/mgnet-kaggle.zip"
(cd "$stage" && zip -qr "$root/dist/mgnet-kaggle.zip" mgnet-kaggle)
rm -rf "$stage"
echo "wrote $root/dist/mgnet-kaggle.zip"
