"""Lock executable, traceable specifications before accessing the evaluator."""
from hypotheses_first import *
from generate_groups import spec
def command(p):
    k=p['relation']
    return dict(model_pair=k,model_change=p['direction'],relations={k:[p['base']*100,p['local']*100,p['smaller']]})
def compile_rules(n,g):
    t=train(n,g)
    c,d=lexicon(n,t)
    ref=pd.read_pickle(SRC/n/f'fold{g}/reference.pkl')
    assert len(ref)==90000
    source=json.loads(packet(n,g,'screen').read_text())
    reviews=answers(n,g,'review')
    prompts=answers(n,g,'propose')
    rows=[]
    for p,r,original in zip(source,reviews,prompts,strict=True):
        assert all(p[k]==v for k,v in original.items())
        key=p['triple']
        if not key:omit=p['status']
        elif not r['plausible']:omit='현실성 검토 보류'
        elif not r['compatible']:omit='설명과 조건 불일치'
        else:omit=''
        x,y=p['relation'].split('/')
        z=p['extra']
        rec=dict(**p,**r,omit=omit,x=x,y=y,z=z,valid_check=bool(key),check=p['prediction'],
                 skip_change=omit or ('' if r['reasoned'] else '관계 설명 부족'),reference_hits=None,
                 situation_ko=p['situation'],why_it_matters_ko=p['stakes'],rule_ko='')
        if key:
            a,b,f=key.split('+')
            assert {a,b,f}.intersection(concepts(n,c)[p['anchor']])
            assert len({c[k][1] for k in (a,b,f)}|{d[k][1] for k in (x,y,z)})==6
            assert (states(t,c,key)==7).sum()==p['train_hits']
            rec['reference_hits']=int((states(ref,c,key)==7).sum())
            if not omit:
                rec['rule_ko']=' · '.join(c[k][0] for k in (a,b,f))
                assert rec['rule_ko']==p['scenario']
                if not rec['skip_change']:
                    rec['target']=spec(command(p))
                    rec['rule_ko']+=f" | {d[x][0]} 여부에 따른 {d[y][0]} 비율 차이 목표 {100*rec['target']:+.2f}%p"
        rows.append(rec)
    count=sum(not q['omit'] for q in rows)
    for p in rows:p['allocation']=N//count if not p['omit'] else 0
    packet(n,g,'rules').write_text(json.dumps(rows,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    return rows

if __name__=='__main__':
    a=pd.DataFrame([r for n,g in JOBS for r in compile_rules(n,g)])
    a.to_csv(RES/'rules.csv',index=False)
    print(a.groupby(['dataset','fold']).allocation.sum())
    print(a.groupby('omit').size())
    print(a[a.train_hits==0][['dataset','fold','scenario','reference_hits','omit']].to_string(index=False))
    print('no control',len(a[(a.allocation>0)&(a.reference_hits==0)]))
