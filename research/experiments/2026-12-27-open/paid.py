"""Metered one-shot acquisition. Offline replay never invokes this file."""
from open_plans import *
import requests,sys
from concurrent.futures import ThreadPoolExecutor
def ask(job):
    n,g=job
    f=packet(n,g,'output')
    if f.exists():return
    data=body(n,g)
    assert data==packet(n,g,'input').read_bytes() and len(data)<=10000
    assert 15*(12000*.41+2300*1.61)/1e6<.15
    (OUT/f'{n}_{g}.attempt').touch(exist_ok=False)
    r=requests.post('https://openrouter.ai/api/v1/chat/completions',data=data,headers={'Content-Type':'application/json','Authorization':'Bearer '+os.environ['OPENROUTER_API_KEY']},timeout=120,allow_redirects=False)
    r.raise_for_status()
    a=r.json()
    item=dict(model=a['model'],cost=a['usage']['cost'],tokens=a['usage']['total_tokens'],plans=json.loads(a['choices'][0]['message']['content'])['plans'])
    assert len(item['plans'])==3 and 'gpt-4.1-mini' in item['model']
    f.write_text(json.dumps(item,ensure_ascii=False,indent=2)+'\n')
    print(n,g,item['cost'],flush=True)
if __name__=='__main__':
    if sys.argv[1:]!=['--authorized-15']:raise SystemExit('No requests without authorization')
    ask(JOBS[0])
    with ThreadPoolExecutor(3) as pool:list(pool.map(ask,JOBS[1:]))
    print(sum(json.loads(packet(n,g,'output').read_text())['cost'] for n,g in JOBS))
