#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

if [[ $# -lt 2 ]]; then
    echo "Usage: $0 DATASET GPU_ID" >&2
    exit 2
fi
dataset=$1
gpu=$2
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd -- "$script_dir/.." && pwd)
configs=("$repo_dir/configs/$dataset/vit/"config*.yaml)
if [[ ${#configs[@]} -eq 0 ]]; then
    echo "No vit/config*.yaml files found for $dataset" >&2
    exit 1
fi
log_dir="$repo_dir/../logs"
mkdir -p -- "$log_dir"
run_stamp=$(date +%Y%m%d_%H%M%S)
for config in "${configs[@]}"; do
    name=$(basename -- "$config" .yaml)
    log_file="$log_dir/${dataset}_vit_${name}_${run_stamp}.log"
    echo "Training $config; log: $log_file"
    CUDA_VISIBLE_DEVICES="$gpu" "${LYTIMET_PYTHON:-python}" "$repo_dir/main.py" "$config" NA > "$log_file" 2>&1
done
