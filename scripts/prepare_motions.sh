#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for skill in locomotion low-step high-step low-climb-76 high-climb-76; do
    component="motions-$skill"
    python3 scripts/download_assets.py "$component" --destination "data/$component"
    teacher_dir="data/teacher/php-$component-v1"
    mkdir -p "$teacher_dir"
    for file in data/"$component"/*_motion.npz data/"$component"/*_terrain.npy; do
        name="${file##*/}"
        if [[ ! "$file" -ef "$teacher_dir/$name" ]]; then
            ln -s "../../$component/$name" "$teacher_dir/$name"
        fi
    done
done
