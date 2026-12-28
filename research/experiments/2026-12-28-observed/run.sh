#!/usr/bin/env bash
# Reuse public candidate texts and a completed private Type 2 run. No API calls.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
: "${NEXT:?fresh output folder}" "${FROZEN:?completed expansion run}"
[[ ! -e "$NEXT" && -d "$FROZEN/data" ]]
bash prepare.sh
bash bench.sh
source env.sh
python candidates.py
python frozen.py
python generate_id.py
python report_id.py
python evaluate_id.py
python fixed_comparison.py
python matched_groups.py
python maps_id.py
python masks_id.py --project --measure
python pictures.py
python coverage_plot.py
python book_id.py
python verify.py
