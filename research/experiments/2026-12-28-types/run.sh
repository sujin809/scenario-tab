#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export B="$PWD"
: "${W:?previous common experiment directory}" "${S:?new external absolute path}" "${LLMROOT:?source LLMTab folder}"
[[ "$S" == /* && "$S" != "$W" && "$S" != "$(cd ../../.. && pwd)"* && ! -e "$S/output" ]]
mkdir -p "$S"
bash bench.sh
source runtime.sh
python discover.py
python generate_types.py
python utility_types.py
python evaluate_types.py
python maps_types.py
python output_tables.py
python verify.py
