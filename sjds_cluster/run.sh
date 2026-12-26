#!/usr/bin/env bash
# Usage: bash run.sh /path/to/LLMTab/sjds_v3 /path/to/new-results
set -euo pipefail
if [[ $# != 2 ]]; then
  echo "Expected sjds_v3 directory and a new output path" >&2
  exit 2
fi
here="$(cd "$(dirname "$0")" && pwd)"
src="$(cd "$1" && pwd)"
mkdir -- "$2"
out="$(cd "$2" && pwd)"
cd "$src"
export PYTHONPATH="$src:$here:$here/../sjds_dag"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
runner="${PYTHON:-python}"
office="${REPORT_PYTHON:-$runner}"
"$runner" -c 'import sjds.common, numpy,pandas,sklearn,scipy,umap,python_calamine,matplotlib'
"$office" -c 'import pandas, openpyxl'
for name in adult default shoppers; do
  "$runner" "$here/groups.py" "$name" "$out"
  "$runner" "$here/cards.py" "$name" "$out"
  "$runner" "$here/generate.py" "$name" "$out"
  "$runner" "$here/measure.py" "$name" "$out"
done
"$runner" "$here/sensitivity.py" "$out"
"$runner" "$here/context_check.py" "$out"
for g in 1 2 3 4 5; do
  "$runner" "$here/credit_context.py" "$out" "$g"
  "$runner" "$here/credit_eval.py" "$out" "$g"
done
for name in adult default shoppers; do
  "$runner" "$here/umap_map.py" "$name" "$out"
done
"$runner" "$here/visualize.py" "$out" "$out"
"$office" "$here/workbook.py" "$out" "$out"
