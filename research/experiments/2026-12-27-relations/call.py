"""Run only once under explicit authorization. Not invoked by replay."""
from proposal import *
from concurrent.futures import ThreadPoolExecutor
import requests,sys
def ask(job):
    n,g=job
    dest=packet(n,g,'output')
    if dest.exists():return
    r=packet(n,g,'input').read_bytes()
    assert len(r)<15000 and 15*(.41*16000+1.61*1500)/1e6<.15
    assert json.loads(r)==payload(select(n,load(n,g)))
    (OUT/f'{n}_{g}.attempt').touch(exist_ok=False)
    response=requests.post('https://openrouter.ai/api/v1/chat/completions',data=r,headers={'Content-Type':'application/json','Authorization':'Bearer '+os.environ['OPENROUTER_API_KEY']},timeout=120,allow_redirects=False)
    response.raise_for_status()
    a=response.json()
    rec=dict(model=a['model'],cost=a['usage']['cost'],plans=json.loads(a['choices'][0]['message']['content'])['plans'])
    dest.write_text(json.dumps(rec,indent=2,ensure_ascii=False)+'\n')
    print(n,g,rec['cost'],[(p['triple'],p['repaired']) for p in proposals(n,g)],flush=True)
if __name__=='__main__':
    if sys.argv[1:]!=['--authorized-15']:sys.exit('Explicit approval required')
    ask(JOBS[0])
    with ThreadPoolExecutor(3) as ex:list(ex.map(ask,JOBS[1:]))
    print(sum(json.loads(packet(n,g,'output').read_text())['cost'] for n,g in JOBS))
