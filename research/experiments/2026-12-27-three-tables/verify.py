"""Run offline on the published aggregates only. Python 3.12 standard library."""
from pathlib import Path
import json, csv, math, statistics, zipfile

here=Path(__file__).resolve().parent

def read(label):
    with (here/'results'/(label+'.csv')).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))

def index(label,keys):
    d={}
    for row in read(label):
        k=tuple(row[c] for c in keys.split())
        assert k not in d,(label,k)
        d[k]=row
    return d

def eq(a,b):
    assert math.isclose(float(a),float(b),abs_tol=1e-9),(a,b)

n={'Adult':48842,'Credit':30000,'Shoppers':12330}
splits=index('splits','dataset fold')
assert len(splits)==15
for name,count in n.items():
    assert sum(int(splits[name,str(i)]['held']) for i in range(5))==count
bench=index('benchmark','dataset method')
assert len(bench)==23
for name in n:
    a=bench[name,'Adaptive DAG']
    assert a['source']=='rerun' and a['n']=='10000'
    eq(a['pair'],min(float(r['pair']) for (k,_),r in bench.items() if k==name))
gen=index('gen','dataset fold seed rank')
assert len(gen)==180 and all(int(r['generated'])==3000 for r in gen.values())
states=index('scenarios','dataset fold rank')
assert len(states)==45 and min(int(r['support']) for r in states.values())==393
cost=0
for (name,g),s in splits.items():
    assert int(s['training'])+int(s['held'])==n[name]
    req=json.loads((here/'plans'/f'{name}_{g}.input.json').read_text())
    assert len(req['messages'])==1
    prof=json.loads(req['messages'][0]['content'].splitlines()[-1])
    assert set(prof)=={'table','rows','events','unforced','unforced_pct','pairs'}
    assert prof['table']==name and prof['rows']==int(s['training'])
    out=json.loads((here/'plans'/f'{name}_{g}.output.json').read_text())
    assert 'gpt-4.1-mini' in out['model']
    cost+=out['cost']
    assert len(set(p['pair'] for p in out['plans']))==3
    for i,p in enumerate(out['plans'],1):
        a=states[name,g,str(i)]
        assert p['pair']==a['pair']
        b=prof['pairs'][p['pair']]
        assert int(a['joint'])==b[1] and int(a['opportunities'])==b[0]
        eq(a['training_given'],b[1]/b[0])
assert 0<=cost<=.15
r=index('recovery','dataset fold rank arm seed')
s=index('means','dataset fold rank arm')
assert len(r)==270 and len(s)==90
for k,v in s.items():
    for field in ['coverage','precision','focused','unique','conditional_tvd','pair_tvd','event','hit','close','response']:
        eq(v[field],statistics.mean(float(r[k+(i,)][field]) for i in ('101','202','303')))
    eq(v['coverage'],float(v['hit'])/int(v['held']))
    eq(v['precision'],float(v['close'])/3000)
    assert 0<=float(v['focused'])<=float(v['coverage'])+1.e-9
for field,want in [('coverage',3),('response',15),('event',15)]:
    eq(sum(float(s[k+('1','Type 2')][field])>float(s[k+('1','Type 1')][field]) for k in splits),want)
tests=read('test')
assert len(tests)==45 and sum(float(row['holm'])<.05 and row['rank']=='1' for row in tests)==0
m=index('matched','dataset fold rank seed arm')
assert len(m)==270
for key,a in m.items():
    eq(a['matched'],m[key[:-1]+('Type 1',)]['matched'])
for arm,val in [('Type 1',.073808),('Type 2',.096242)]:
    assert abs(statistics.mean(float(m['Credit','2','1',seed,arm]['coverage']) for seed in ['101','202','303'])-val)<1.e-6
u=index('utility','dataset fold scope arm')
d=index('utility_seeds','dataset fold scope seed arm')
assert len(u)==180 and len(d)==540
wins=0
for k in splits:
    for scope in ['전체','집단별']:
        base=k+(scope,)
        baseline=max(int(u[base+(a,)]['hits']) for a in ['실측만','실측 복원추출 추가','Type 1 추가'])
        if scope=='집단별':
            wins+=int(u[base+('Type 2 사전 1순위',)]['hits'])>baseline
        for seed in ['101','202','303']:
            rows=[v for key,v in d.items() if key[:-1]==base+(seed,)]
            sizes={int(v['added']) for v in rows if v['arm']!='실측만'}
            assert len(rows)==6 and len(sizes)==1 and min(sizes)>0
assert wins==1
assert (here/'SJDS_results.pdf').read_bytes().startswith(b'%PDF-')
with zipfile.ZipFile(here/'SJDS_tables.xlsx') as wb:
    assert wb.testzip() is None
    assert sum(k.startswith('xl/worksheets/sheet') and k.endswith('.xml') for k in wb.namelist())==11
print(f'OK. {sum(n.values()):,} evaluation rows, 15 splits, 45 plans, cost USD {cost:.7f}, 180 generated tables, 540 prediction fits.')
