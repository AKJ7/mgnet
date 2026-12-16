#!/bin/bash
# Run the MgNet experiments on Kaggle through its API (needs an API token in ~/.kaggle/access_token).
#   kaggle_run.sh push      build the code bundle, create/update the private dataset <user>/mgnet-code,
#                           push mgnet_kaggle.ipynb as the private kernel <user>/mgnet-experiments on GPU T4 x2 (it starts running)
#   kaggle_run.sh status    show the kernel's status
#   kaggle_run.sh logs      print the execution log of the latest run
#   kaggle_run.sh output    download the kernel's output (results and logs archives) to dist/kaggle-output/
# Everything stays private: datasets and kernels are created without --public / with is_private true.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
# Kaggle CLI 2.x (reads ~/.kaggle/access_token) needs Python >= 3.11, so it runs in its own uv tool environment,
# not in the project's (Python 3.10). It does not declare its dependency on six.
kaggle() { uv tool run --python 3.12 --from kaggle==2.2.5 --with six kaggle "$@"; }
user=$(kaggle config view 2>/dev/null | awk '/username/ {print $NF}' || true)
[ -n "$user" ] || { echo "no Kaggle credentials: create an API token on kaggle.com (Settings -> API) and save it as ~/.kaggle/access_token (chmod 600)"; exit 1; }
dataset="$user/mgnet-code"
kernel="$user/mgnet-experiments"
stage="$root/dist/kaggle"

case "${1:-}" in
  push)
    "$here/make_bundle.sh"
    rm -rf "$stage" && mkdir -p "$stage/dataset" "$stage/kernel"
    cp "$root/dist/mgnet-kaggle.zip" "$stage/dataset/"
    cat > "$stage/dataset/dataset-metadata.json" <<JSON
{"title": "mgnet-code", "id": "$dataset", "licenses": [{"name": "other"}]}
JSON
    if kaggle datasets status "$dataset" >/dev/null 2>&1; then
      kaggle datasets version -p "$stage/dataset" -m "code bundle $(date -Iseconds)"
    else
      kaggle datasets create -p "$stage/dataset"
    fi
    cp "$here/mgnet_kaggle.ipynb" "$stage/kernel/"
    cat > "$stage/kernel/kernel-metadata.json" <<JSON
{"id": "$kernel", "title": "mgnet-experiments", "code_file": "mgnet_kaggle.ipynb", "language": "python",
 "kernel_type": "notebook", "is_private": true, "enable_gpu": true, "enable_tpu": false, "enable_internet": true,
 "dataset_sources": ["$dataset"], "competition_sources": [], "kernel_sources": []}
JSON
    echo "waiting a minute for the new dataset version to be processed"; sleep 60
    kaggle kernels push -p "$stage/kernel" --accelerator NvidiaTeslaT4  # GPU T4 x2
    ;;
  status)
    kaggle kernels status "$kernel"
    ;;
  logs)
    kaggle kernels logs "$kernel"
    ;;
  output)
    mkdir -p "$root/dist/kaggle-output"
    kaggle kernels output "$kernel" -p "$root/dist/kaggle-output"
    ls -la "$root/dist/kaggle-output"
    ;;
  *)
    echo "usage: $0 push|status|logs|output"; exit 2
    ;;
esac
