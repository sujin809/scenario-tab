"""Single authorized OpenRouter call per pre-created per-fold payload. Never needed for replay."""
import json,os,sys
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from design import *
def run(g):
    assert g in range(5)
    path=Path(f'plans/{g}_input.json')
    query=json.loads(path.read_text())
    assert query==payload(profile(keepcols(pd.read_pickle(f'train/{g}.pkl'))))
    raw=json.dumps(query).encode()
    assert len(raw)<16000 and 5*(.41*16000+1.61*1800)/1e6 < .10
    output=Path(f'plans/{g}_output.json')
    if output.exists():return
    req=Request('https://openrouter.ai/api/v1/chat/completions',data=raw,
                headers={'Content-Type':'application/json','Authorization':'Bearer '+os.environ['OPENROUTER_API_KEY']})
    Path(f'plans/{g}_attempt').touch(exist_ok=False)
    try:
        with urlopen(req,timeout=120) as response:
            ans=json.load(response)
    except HTTPError as e:
        try:err=json.loads(e.read())['error']['message']
        except Exception:err='Error'
        print('Request rejected',e.code,str(err).replace(os.environ['OPENROUTER_API_KEY'],'[redacted]')[:250])
        sys.exit(2)
    clean={k:ans.get(k) for k in ['model','usage','choices']}
    output.write_text(json.dumps(clean,ensure_ascii=False,indent=2))
    print('cost',g,ans.get('model'),ans.get('usage',{}).get('cost'),flush=True)
    proposals=json.loads(ans['choices'][0]['message']['content'])['proposals']
    assert len(proposals)==5
    print('unique',len(set((p['state'],p['band'],p['transition']) for p in proposals)),flush=True)
if __name__=='__main__':
    for g in sys.argv[1:]:run(int(g))
