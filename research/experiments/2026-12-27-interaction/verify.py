"""Verify the published study with only the standard library. No input data, API or scratch path."""
from pathlib import Path
from collections import Counter
from statistics import mean
from math import isclose
import json,csv,zipfile

HERE=Path(__file__).resolve().parent
RES=HERE/'results'
OLD=HERE.parent/'2026-12-27-three-tables'/'results'
def load(file,root=RES):
    with (root/(file+'.csv')).open() as f:return list(csv.DictReader(f))
def key(r):return r['dataset'],int(r['fold'])
def near(a,b):assert isclose(float(a),float(b),abs_tol=1e-10),(a,b)
def avg(data,k):return mean(float(r[k]) for r in data)
def one(data,**kw):
    total=[r for r in data if all(r[k]==str(v) for k,v in kw.items())]
    assert len(total)==1,kw
    return total[0]
for k,n in dict(splits=15,benchmark=12,stability=3,gen=135,means=90,recovery=270,
    matched=270,scenarios=45,primary=15,target=135,utility=210,utility_seeds=630,utility_primary=30).items():
    assert len(load(k))==n,k
bench=load('benchmark')
assert set(r['method'] for r in bench)=={'Ours','CTGAN','TVAE','TabDDPM'}
for r in bench:
    old=one(load('benchmark',OLD),dataset=r['dataset'],method='Adaptive DAG' if r['method']=='Ours' else r['method'])
    for k in ('pair','c2st','f1','auc'):near(r[k],old[k])
assert load('splits')==load('splits',OLD)
for n,total in zip(('Adult','Credit','Shoppers'),(48842,30000,12330)):
    x=[r for r in load('splits') if r['dataset']==n]
    assert len(x)==5 and sum(int(r['held']) for r in x)==total
    assert all(int(r['held'])+int(r['training'])==total for r in x)

cost=0
for r in load('splits'):
    n,g=key(r)
    file=HERE/'plans'/f'{n}_{g}'
    req=json.loads(file.with_suffix('.input.json').read_text())
    packet=json.loads(req['messages'][0]['content'].split('\n')[-1])
    ans=json.loads(file.with_suffix('.output.json').read_text())
    assert packet['table']==n and packet['rows']==int(r['training'])
    assert set(packet)=={'table','rows','options','unforced','unforced_pct'}
    assert all(s not in json.dumps(packet) for s in ('PageValues','income','Revenue','PAY_0','default','held','hidden'))
    assert len(ans['plans'])==len(set(p['triple'] for p in ans['plans']))==3
    cost+=ans['cost']
    for rank,p in enumerate(ans['plans'],1):
        row=one(load('scenarios'),dataset=n,fold=g,rank=rank)
        choice=packet['options'][p['triple']]
        assert all(row[k]==p[k] for k in p)
        assert row['scenario']==' · '.join(choice['events'])
        assert int(row['train_count'])==choice['observed']<choice['expected']
assert 0<cost<.15
near(cost,.0135524)
gen=load('gen')
assert all(int(r['edited'])==4*int(r['moved'])==4*(int(r['after'])-int(r['before'])) for r in gen)
assert all(0<=int(r['moved'])<=int(r['requested']) for r in gen)
recovery=load('recovery')
for z in gen:
    info={k:z[k] for k in ['dataset','fold','rank','seed']}
    b,t=[one(recovery,**info,arm='Type '+i) for i in ['1','2']]
    assert int(z['before'])==int(b['count']) and int(z['after'])==int(t['count'])
    assert int(t['hit'])-int(b['hit'])==int(t['gained'])-int(t['lost'])
    for j in [b,t]:
        near(j['coverage'],int(j['hit'])/int(j['held']))
        near(j['precision'],int(j['close'])/3000)
primary=load('primary')
seen=restored=0
for r in primary:
    rows=[v for v in recovery if key(v)==key(r) and v['rank']=='1']
    for arm,prefix in [('Type 1','baseline_'),('Type 2','')]:
        for k in ['coverage','precision','count','pair_tvd']:
            near(r[prefix+k],avg([v for v in rows if v['arm']==arm],k))
    if int(float(r['train_count']))==0 and int(float(r['held_count']))>0:
        seen+=1
        assert float(r['baseline_count'])>0
        a,b=[avg([w for w in load('target') if key(w)==key(r) and w['arm']==arm],'hits') for arm in ['Type 1','Type 2']]
        restored+=b>a
assert (seen,restored)==(8,7)
assert sum(float(r['train_count'])==0 for r in primary)==13
assert all(float(r['held_count'])==0 for r in primary if r['dataset']=='Credit')
assert sum(float(r['coverage'])>float(r['baseline_coverage'])+1e-10 for r in primary)==11
assert sum(float(r['previous_coverage'])>float(r['baseline_coverage'])+1e-10 for r in primary)==3
assert sum(float(r['coverage'])>float(r['previous_coverage'])+1e-10 for r in primary)==13
assert sum(float(r['forecast_correct'] or 0) for r in primary)==5
assert round((avg(primary,'coverage')-avg(primary,'baseline_coverage'))*100,2)==.69
assert round((avg(primary,'matched_coverage')-avg(primary,'baseline_matched_coverage'))*100,2)==.06
u=load('utility_primary')
f=[r for r in u if r['scope']=='집단별']
wins=[int(r['hits'])-max(int(r[k]) for k in ('type1','resample','real')) for r in f]
assert Counter(x for x in wins if x>0)==Counter({1:2})
assert all(float(r['type1_lo'])<=0<=float(r['type1_hi']) for r in f)
bag={}
for r in load('utility_seeds'):
    if r['arm']!='실측만':bag.setdefault((*key(r),r['scope'],r['seed']),[]).append(int(r['added']))
assert len(bag)==90 and all(len(v)==6 and len(set(v))==1 for v in bag.values())
assert len(list((HERE/'figures').glob('*.png')))==8
assert (HERE/'SJDS_results.pdf').read_bytes().startswith(b'%PDF-')
with zipfile.ZipFile(HERE/'SJDS_tables.xlsx') as z:
    assert not z.testzip() and len([n for n in z.namelist() if n.startswith('xl/worksheets/sheet')])==12
print('Verified 15 folds, 45 proposals, 135 interventions, 30 tasks, 12 sheets; API cost $%.7f'%cost)
