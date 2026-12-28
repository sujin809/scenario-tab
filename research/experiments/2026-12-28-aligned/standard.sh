set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$LLMROOT/sjds_v3"
PYTHONPATH="$PWD:$ROOT/sjds_dag:$C/../2026-12-27-three-tables:$C/../2026-12-27-open" python "$D/standard.py"
