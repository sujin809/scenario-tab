#!/usr/bin/env bash
# LLMROOT must contain the supplied SJDS_cloud_resume.zip LLMTab tree.
# No new inference or network requests. Outputs containing rows stay outside git.
set -euo pipefail
source "$(dirname "$0")/env.sh"
unset OPENROUTER_API_KEY
[[ -d "$LLMROOT/sjds_v3/v4/precision" ]]
[[ ! -e "$OUT/Adult/fold0" && ! -e "$SRC/Adult/ready" ]] || { echo 'Set W to a fresh external directory.' >&2; exit 1; }
(
 cd "$LLMROOT/sjds_v3"
 PYTHONPATH="$PWD:$ROOT/sjds_dag:$E/../2026-12-27-three-tables:$E/../2026-12-27-open" python "$E/benchmark_standard.py"
)
for name in Credit Adult Shoppers; do python common_split.py "$name"; done
python type1.py
python planning.py input
python make_local.py propose
python planning.py screen
python make_local.py review
python planning.py rules
python synth.py
python tasks_new.py prepare
python tasks_new.py
python evidence.py
python appraisal.py
python fixed_base.py
python bench_folds.py
python supplemental.py
python display_scores.py
python projections.py
python figures_new.py other
python figures_new.py
python report.py
python verify.py
