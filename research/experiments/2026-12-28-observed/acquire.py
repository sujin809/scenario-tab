"""Optional paid acquisition. Reproduction uses plans/ directly, never this command."""
import sys
from concurrent.futures import ThreadPoolExecutor
import requests
from candidates import WORK, TOP, packet, keys, json, os

def call(key):
    output=TOP/'plans'/f'{key}.json'
    if output.exists():return
    data=(WORK/'profiles'/f'{key}.json').read_bytes()
    assert data==packet(key) and len(data)<4900
    (WORK/'profiles'/f'{key}.attempt').touch(exist_ok=False)
    reply=requests.post('https://openrouter.ai/api/v1/chat/completions',
        data=data,headers={'Content-Type':'application/json','Authorization':'Bearer '+os.environ['OPENROUTER_API_KEY']},
        timeout=135,allow_redirects=False)
    if reply.status_code!=200:
        print(key,reply.status_code,reply.json().get('error',{}).get('message','')[:160],flush=True)
        reply.raise_for_status()
    v=reply.json()
    (WORK/'profiles'/f'{key}.response').write_text(json.dumps(v))
    p=json.loads(v['choices'][0]['message']['content'])
    record=dict(model=v['model'],cost=v['usage']['cost'],input_tokens=v['usage']['prompt_tokens'],
                output_tokens=v['usage']['completion_tokens'],proposal=p)
    assert record['cost']<.25/57 and 'gpt-4.1-mini' in record['model']
    temp=output.with_suffix('.part')
    temp.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    temp.rename(output)
    print(key, record['cost'],p[p['selected']]['pair'],flush=True)

if __name__=='__main__':
    assert sys.argv[1:]==['--authorized-57'] and len(keys())==57
    assert 57*((4900+1000)*.4+1100*1.6)/1e6 < .25
    assert os.environ.get('OPENROUTER_API_KEY')
    call(keys()[0])
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(call,keys()[1:]))
