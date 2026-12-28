set -eu
cd "$(dirname "${BASH_SOURCE[0]}")"
export E=$PWD ROOT=$(cd ../../.. && pwd) V=$PWD/../2026-12-27-verified
: "${W:?external work directory}" "${LLMROOT:?data folder}"
[[ "$W" == /* && "$W" != "$ROOT"* ]]
export W LLMROOT
export SRC=$W/input OUT=$W/output PRIOR=$W/prior REF=$W/input
export NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR=$W/mpl NUMBA_CACHE_DIR=$W/numba
mkdir -p "$W"/{input,output,logs,mpl,cache} results plans figures
export PYTHONPATH="$PWD:$V:$PWD/../2026-12-27-open:$PWD/../2026-12-27-relations:$PWD/../2026-12-27-conditional-groups:$PWD/../2026-12-27-interaction:$PWD/../2026-12-27-three-tables:$ROOT:$ROOT/sjds_cluster:$ROOT/sjds_dag:$PWD/../2026-12-27-credit/replay:$PWD/../2026-12-27-umap-layout:$PWD/../2026-12-28-main-umap"
