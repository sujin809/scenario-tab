"""Replay the archived five-split comparison from local UCI input files."""
import os,subprocess,sys
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
def run(module,*args):
 subprocess.run([sys.executable,'-m','v4.'+module,*map(str,args)],check=True)
for m in ('adult','default','shoppers'):
 for s in range(1214,1219):
  for k in (2,3):
   run('experiment_b.generate' if k==2 else 'ood_xgb.type3',m,s)
   run('c_related.generate',m,s,k)
   run('c_related.evaluate',m,s,k,'S8')
   run('c_related.evaluate',m,s,k)
run('related1221.report')
run('c_related.report')
