#!/usr/bin/env bash
set -euo pipefail
cd "${BENCHROOT:-$LLMROOT}/sjds_v3"
export D="$LAB"
export PYTHONPATH="$PWD:$ROOT/sjds_dag:$C/../2026-12-27-three-tables:$C/../2026-12-27-open"
python "$EDGE/../2026-12-28-aligned/standard.py"
