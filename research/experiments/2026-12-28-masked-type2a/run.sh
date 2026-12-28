#!/usr/bin/env bash
# Use the existing outer training partitions. No API calls, no outer evaluation tables.
set -euo pipefail
job=$(cd "$(dirname "$0")" && pwd)
: "${MASKED_WORK:?new absolute path outside the repository}"
: "${S0:?existing types folder containing input}" "${S:?completed edges folder}"
[[ -d "$S0/input" && -d "$S/output" && "$MASKED_WORK" == /* && ! -e "$MASKED_WORK" ]]
[[ "$(realpath -m "$MASKED_WORK")" != "$(cd "$job/../../.." && pwd)"* ]]
export MASKED_WORK
source "$job/../2026-12-28-edges/env.sh"
cd "$job"
umask 077
mkdir -p "$MASKED_WORK" results
python pilot.py
python score.py
python credit_example.py
python summarize.py
