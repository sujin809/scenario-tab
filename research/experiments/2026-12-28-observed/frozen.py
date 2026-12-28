"""Read-only reuse of Type 2. Never call its sampler or change its selection reference."""
from pathlib import Path
import os, shutil, hashlib
import pandas as pd
import design
from candidates import WORK, TOP, NAMES

ARCH = Path(os.environ['ARCH']).resolve()
MASKS = Path(os.environ['MASKS']).resolve()
OLD_RUN=Path(os.environ['FROZEN'])
R=TOP/'results'
assert WORK.resolve()!=OLD_RUN.resolve() and design.OUT.resolve()==(WORK/'data').resolve()

def base(key):
    return pd.read_pickle(design.dest(key)/'base.pkl')

# Keep archived evaluators intact. Replace only their output and Type 1 reference paths.
design.evaluation_base=base
design.R=R
def freeze():
    checks=[]
    for key in design.JOBS:
        target=design.dest(key)
        source=OLD_RUN/target.relative_to(WORK)
        target.mkdir(exist_ok=True,parents=True)
        for f in sorted(source.glob('*')):
            if not (f.name.startswith(('scenario_', 'plain_')) and f.suffix=='.pkl'
                    or f.name in ('valid.csv','valid_seeds.csv','selection.csv','selection.pkl')):continue
            dst=target/f.name if f.name!='selection.pkl' else target/'type2_reference.pkl'
            if not dst.exists():shutil.copyfile(f,dst)
            digest=hashlib.sha256(f.read_bytes()).hexdigest()
            assert hashlib.sha256(dst.read_bytes()).hexdigest()==digest
            checks.append(dict(**design.meta(key),file=dst.name,sha256=digest))
        assert all((target/f'scenario_{s}.pkl').exists() for s in design.SEEDS)
    pd.DataFrame(checks).to_csv(R/'frozen_files.csv',index=False)
    for stem in ['valid','valid_seeds','review','selection']:
        shutil.copyfile(ARCH/'results'/f'{stem}.csv',R/f'{stem}.csv')
    print(len(checks),'frozen inputs verified',flush=True)

if __name__=='__main__':freeze()
