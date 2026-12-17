from pathlib import Path
import sys,subprocess,os
name=sys.argv[1]
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
def run(module):
 with open('final/'+name+'/'+module+'.log','w') as f:
  subprocess.run([sys.executable,'-u','-m','v3.'+module,name],stdout=f,stderr=subprocess.STDOUT,check=True)
 print(name,module,flush=True)
if __name__=='__main__':
 run('run')
 from concurrent.futures import ThreadPoolExecutor
 with ThreadPoolExecutor(3) as pool:
  jobs=[pool.submit(run,m) for m in ['maps','score','hold']]
  jobs[0].result()
  run('plot')
  for job in jobs:job.result()
