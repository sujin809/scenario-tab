import subprocess,sys
for m in ['statRaw','statGlobal']:
 subprocess.run([sys.executable,'-m','v3.t1',sys.argv[1],m],check=True)
