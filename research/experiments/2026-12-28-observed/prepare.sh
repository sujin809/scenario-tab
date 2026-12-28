set -eu
source env.sh
(cd "$BENCHROOT/sjds_v3" && PYTHONPATH="$PWD:$ROOT/sjds_dag" python "$PROJECT/extract.py")
python - <<'PY'
from design import JOBS,fit_table
from pathlib import Path
import os
for key in JOBS:
    n,g,j=key
    t=fit_table(key)
    t.to_pickle(Path(os.environ['NEXT'])/'train'/f'{n}_{g}_{j}.pkl')
    if not j and g==0: print(n,list(t))
PY
