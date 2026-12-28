set -euo pipefail
source "$(dirname "$0")/env.sh"
[[ ! -e "$SRC/Adult/ready" ]]
for n in Adult Credit Shoppers; do
  mkdir -p "$SRC/$n"
  cp "$PRIOR_W/input/$n"/{train*.pkl,hidden*.pkl,labels*.npy,ready,layout.npy} "$SRC/$n/"
done
cp "$C/results/"{groups,splits,assignment}.csv results/
python "$C/type1.py"
python - <<'PY'
import pandas as pd, os
from pathlib import Path
src = Path(os.environ['SRC'])
files=list(src.glob('*/fold*/*.pkl'))
assert len(files)==75
for p in files:
    pd.testing.assert_frame_equal(pd.read_pickle(p),pd.read_pickle(Path(os.environ['PRIOR_W'])/'input'/p.relative_to(src)),check_exact=True)
    if p.name=='fresh.pkl':
        out=Path(os.environ['OUT'])/p.parent.relative_to(src)
        out.mkdir(parents=True,exist_ok=True)
        pd.concat([pd.read_pickle(p.parent/'101_0.pkl'),pd.read_pickle(p).iloc[:7000]],ignore_index=True).to_pickle(out/'base.pkl')
print('All Type 1 rows identical')
PY
python "$C/bench_folds.py"
