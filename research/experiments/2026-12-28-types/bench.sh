set -euo pipefail
cd "$(dirname "$0")"
export B="$PWD" D="$PWD/../2026-12-28-aligned"
: "${S:?fresh external directory}"
export A="$S"
mkdir -p "$B/results" "$B/figures"
# Run the exact same generators and benchmarks but route files to the new experiment.
sed 's|export D=.*|export D="$B"|' "$D/env.sh" > "$S/env-types.sh"
(
source "$S/env-types.sh"
cd "$LLMROOT/sjds_v3"
PYTHONPATH="$PWD:$ROOT/sjds_dag:$C/../2026-12-27-three-tables:$C/../2026-12-27-open" python "$B/../2026-12-28-aligned/standard.py"
) & a=$!
sed 's|source .*env.sh"|source "$S/env-types.sh"|' "$D/prepare.sh" > "$S/prepare-types.sh"
bash "$S/prepare-types.sh"
wait "$a"
