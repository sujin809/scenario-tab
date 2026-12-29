#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
if [[ -n "$(ls -A "$NEW")" ]]; then
    echo 'Set NEW to an empty, private working directory for a full replay.' >&2
    exit 1
fi
python split_data.py
python fixed_map.py
python train_one.py
python train_two.py
python project_new.py
python assess_mask.py
python compare_conditions.py
python type2_maps.py
python plot_mask.py
python verify_mask.py
