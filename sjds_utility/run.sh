#!/usr/bin/env bash
# Reproduce from the credit workbook or use an existing local LOCO export.
set -euo pipefail
if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "Usage: bash run.sh /absolute/path/default.xls NEW_OUTPUT_DIR [existing_cluster_run/default]" >&2
  exit 2
fi
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/.." && pwd)"
source_xls="$(realpath "$1")"
test -r "$source_xls"
runner="$(command -v "${PYTHON:-python}")"
if [[ $# -eq 3 ]]; then
  base="$(realpath "$3")"
  test -r "$base/group.npy"
fi
mkdir -- "$2"
out="$(realpath "$2")"
export PYTHONPATH="$here:$root/sjds_cluster:$root/sjds_dag:$root"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$out/private/data"
ln -s "$source_xls" "$out/private/data/default.xls"
cd "$out/private"
"$runner" -c 'import python_calamine, xgboost, credit_context, sjds.common'
if [[ $# -eq 2 ]]; then
  "$runner" "$root/sjds_cluster/groups.py" default "$out/private"
  "$runner" "$root/sjds_cluster/cards.py" default "$out/private"
  "$runner" "$root/sjds_cluster/generate.py" default "$out/private"
  "$runner" "$root/sjds_cluster/context_check.py" "$out/private" default
  for i in 1 2 3 4 5; do
    "$runner" "$root/sjds_cluster/credit_context.py" "$out/private" "$i"
  done
  base="$out/private/default"
fi
"$runner" "$here/risk.py" "$base" "$out"
"$runner" "$here/regenerate.py" "$base" "$out"
"$runner" "$here/discovery.py" "$base" "$out"
"$runner" "$here/verify.py" "$out"
