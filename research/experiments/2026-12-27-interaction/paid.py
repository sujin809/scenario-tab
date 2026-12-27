"""One budget-limited request per training-only prompt. Offline replay uses stored responses."""
import requests
from hypotheses import *
import os,sys
from itertools import product
STUDY=HERE
from concurrent.futures import ThreadPoolExecutor
from time import sleep

def query(key):
    n,g=key
    path=STUDY/'plans'/f'{n}_{g}'
    dest=path.with_suffix('.output.json')
    if dest.exists():return
    data=path.with_suffix('.input.json').read_text()
    t=pd.read_pickle(OUT/n/f'train{g}.pkl')
    assert json.loads(data)==payload(profile(n,t))
    assert len(data.encode())<15000 and 15*(.41*16000+1.61*1400)/10**6<.15
    token=os.environ['OPENROUTER_API_KEY']
    (OUT/(path.name+'.attempt')).touch(exist_ok=False)
    res=requests.post('https://openrouter.ai/api/v1/chat/completions',data=data.encode(),
                      headers={'Content-Type':'application/json','Authorization':'Bearer '+token},
                      timeout=125,allow_redirects=False)
    if res.status_code!=200:
        print('HTTP',res.status_code,n,g,flush=True)
        raise RuntimeError('Check request status, no automatic retry')
    ans=res.json()
    if 'choices' not in ans: raise RuntimeError('Missing choice')
    obj=json.loads(ans['choices'][0]['message']['content'])
    result=dict(model=ans['model'],cost=ans['usage']['cost'],plans=obj['plans'])
    dest.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    getplans(n,g)
    print(n,g,result['cost'],[p['triple'] for p in obj['plans']],flush=True)

if __name__=='__main__':
    if sys.argv[1:]!=['--paid-15']:sys.exit('Explicit paid-run flag required')
    keys=list(product(NAMES,range(5)))
    for n,g in keys:
        assert (STUDY/'plans'/f'{n}_{g}.input.json').stat().st_size<15000
    query(keys[0])
    with ThreadPoolExecutor(max_workers=3) as ex:
        list(ex.map(query,keys[1:]))
    print('Total cost',sum(json.loads(p.read_text())['cost'] for p in (STUDY/'plans').glob('*.output.json')))
