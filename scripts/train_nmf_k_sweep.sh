#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

# Use the active Python environment; override with TRIA_PYTHON if needed.
tria_python="${TRIA_PYTHON:-python}"
template="conf/paper_exp/small_musdb_nmf8.yml"

for k in 3 5 7; do
    run_dir="runs/nmf_k${k}"
    mkdir -p "$run_dir"
    config="$run_dir/config.yml"

    # Keep an exact copy of each run's configuration next to its checkpoints.
    sed \
        -e "s|^save_path: runs_nmf8$|save_path: ${run_dir}|" \
        -e "s|^rhythm_features.nmf_components: 8$|rhythm_features.nmf_components: ${k}|" \
        -e "s|^TRIA.n_feats: 8$|TRIA.n_feats: ${k}|" \
        "$template" > "$config"

    echo "Training NMF K=${k}; checkpoints: ${run_dir}"
    "$tria_python" scripts/train.py --args.load "$config"
done
