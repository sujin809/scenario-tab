"""Two metered stages, one attempt per stage and partition. Not used for replay."""
from hypotheses_first import *
import sys,requests
from concurrent.futures import ThreadPoolExecutor
def call(stage,job):
    n,g=job
    dst=packet(n,g,stage)
    if dst.exists():return
    if stage=='propose':expected=first(n,g)
    else:
        from validate_train import review_request
        expected=review_request(n,g)
    data=packet(n,g,stage+'_input').read_bytes()
    assert json.loads(data)==expected and len(data)<=dict(propose=4200,review=8800)[stage]
    assert 15*(.41*(4200+8800+2000)+1.61*(1450+800))/1e6 < .15
    (OUT/f'{stage}_{n}_{g}.attempt').touch(exist_ok=False)
    r=requests.post('https://openrouter.ai/api/v1/chat/completions',data=data,headers={'Content-Type':'application/json','Authorization':'Bearer '+os.environ['OPENROUTER_API_KEY']},timeout=110,allow_redirects=False)
    r.raise_for_status()
    v=r.json()
    a=dict(model=v['model'],cost=v['usage']['cost'],tokens=v['usage']['total_tokens'],plans=json.loads(v['choices'][0]['message']['content'])['plans'])
    assert len(a['plans'])==3 and 'gpt-4.1-mini' in a['model']
    dst.write_text(json.dumps(a,ensure_ascii=False,indent=2)+'\n')
    print(n,g,a['cost'],flush=True)
if __name__=='__main__':
    if len(sys.argv)!=3 or sys.argv[1]!='--authorized' or sys.argv[2] not in ['propose','review']:sys.exit('Requires approval')
    stage=sys.argv[2]
    call(stage,JOBS[0])
    with ThreadPoolExecutor(4) as pool:list(pool.map(lambda j:call(stage,j),JOBS[1:]))
    print(sum(json.loads(packet(n,g,stage).read_text())['cost'] for n,g in JOBS))
