#!/usr/bin/env bash
# W is the external output of the common + partial runs, A is a new external directory.
set -euo pipefail
cd "$(dirname "$0")"
: "${A:?new directory}" "${W:?previous directory}"
[[ "$A" == /* && ! -e "$A/output" && -d "$W/partial" ]]
bash standard.sh
bash prepare.sh
source env.sh
cp -R "$PRIOR_W/partial" "$W/"
python draw.py
python aligned.py
python predict.py
python assess.py
python maps.py
python compare_previous.py
python summarize_results.py
python workbook.py
python verify_results.py
