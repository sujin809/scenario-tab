set -eu
source env.sh
cd "$BENCHROOT/sjds_v3"
PYTHONPATH="$PWD:$ROOT/sjds_dag" python -u "$PROJECT/bench.py"
