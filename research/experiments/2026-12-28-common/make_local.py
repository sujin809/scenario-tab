"""Text authored in the current LLM conversation. No inference endpoint is contacted."""
from planning import h
import json
from pathlib import Path

def put(n,g,key,items):
    obj={'model':'in-session LLM','cost':0.0,'plans':items}
    dst=h.packet(n,g,key)
    if dst.exists():
        assert json.loads(dst.read_text())==obj
    else:dst.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
def propose():
    for n,g in h.JOBS:
        p=h.profile(n,h.train(n,g))
        rows=[]
        for line in Path('hypotheses.tsv').read_text().splitlines():
            key,tokens,situation,stakes,reason=line.split('\t')
            if key!=n+str(g): continue
            a,rel,di,extra,pred=tokens.split()
            assert a in p['markers'] and rel in p['association_points'] and extra in h.instruments(n)[2]
            direction={'+':'higher','-':'lower'}
            rows.append(dict(situation=situation,stakes=stakes,anchor=a,relation=rel,direction=direction[di],
                             extra=extra,prediction=direction[pred],reason=reason))
        assert len({r['anchor'] for r in rows})==len(rows)==3
        put(n,g,'propose',rows)
def review():
    for n,g in h.JOBS:
        rows=[]
        for line in Path('checks.tsv').read_text().splitlines():
            key,flags,caution=line.split('\t')
            if key!=n+str(g):continue
            a,b,c=[s=='1' for s in flags]
            rows.append(dict(plausible=a,compatible=b,reasoned=c,caution=caution))
        assert len(rows)==3
        put(n,g,'review',rows)
if __name__=='__main__':
    import sys
    {'propose':propose,'review':review}[sys.argv[1]]()
