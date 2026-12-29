#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
if [[ -n "$(ls -A "$COH")" ]]; then
    echo 'Provide an empty COH directory to rerun the experiment.' >&2
    exit 1
fi
(
  cd "$BENCHROOT/sjds_v3"
  PYTHONPATH="$PWD:$ROOT/sjds_dag" python "$STUDY/benchmark.py"
)
(
  source "$STUDY/../2026-12-28-observed/env.sh"
  python "$STUDY/fixed_conditions.py"
)
python sample_two.py
python joint.py
python score_two.py
python distribution.py
python aggregate.py
python plots.py benchmark two
python check_totals.py

# Same six specifications per fold. Only the number of draws changes.
python increase.py
python profiles.py
python attribute_space.py
python breadth.py
python fixed_projection.py
python locate.py
python scale_totals.py
python coverage_panels.py fixed
# A single fit per dataset, with no fitting inside the five-mask plotting loop.
python pooled_map.py
python map_scores.py
python coverage_panels.py joint
python validate_maps.py
