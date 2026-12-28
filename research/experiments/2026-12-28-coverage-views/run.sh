#!/usr/bin/env bash
# Reuse frozen outputs. No generation, remote calls or changes to previous results.
set -euo pipefail
job=$(cd "$(dirname "$0")" && pwd)
: "${VIEWS:?set VIEWS to a new directory outside the repository}"
: "${S:?completed edges run}" "${S0:?completed types run}"
[[ -d "$S/output" && -d "$S0/input" && "$VIEWS" == /* && ! -e "$VIEWS" ]]
[[ "$(realpath -m "$VIEWS")" != "$(cd "$job/../../.." && pwd)"* ]]
export VIEWS
source "$job/../2026-12-28-edges/env.sh"
cd "$job"
umask 077
mkdir -p "$VIEWS" figures results
python spaces.py
python train_map.py
python conditions.py
python context_check.py
python increment.py
python attribution.py
python metrics.py
python summarize.py
python plot.py
