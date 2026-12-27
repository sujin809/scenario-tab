"""Standard-library checks of the public evidence and artifacts."""
from pathlib import Path
import csv, json, zipfile
from statistics import mean
from math import isclose
base=Path(__file__).resolve().parent
def read(stem):
    with (base/'results'/(stem+'.csv')).open() as f:return list(csv.DictReader(f))
def count(t,key):return sum(r[key]=='True' for r in t)
def num(t,key):return sum(int(r[key]) for r in t)
def avg(t,key,p):assert isclose(mean(float(r[key]) for r in t),p,abs_tol=.000051),(key,p)
def key(x):return x['dataset'],x['fold']
for f,n in dict(primary=15,candidates=150,cases=45,effects=90,relationships=45,utility_primary=30,utility=150,utility_seeds=450,gen=135,delivery=135,duplicates=45,scores=180,mixing=60,contribution=45,balanced_relations=7,benchmark=12).items():
    assert len(read(f))==n,f
for f in ['splits','benchmark','stability']:
    assert (base/'results'/(f+'.csv')).read_bytes()==(base.parent/'2026-12-27-conditional-groups'/'results'/(f+'.csv')).read_bytes()
a=read('relationships')
m=[s for s in a if int(s['train_hits'])==0]
assert len(m)==14 and all(min(int(s[k]) for k in ['half_a','half_b','reference_hits'])>0 for s in m)
assert count(m,'sufficient')==9 and count(m,'correct')==2 and count(m,'comparable')==7
assert count(a,'previously_selected')==28
assert sorted(int(r['held_hits']) for r in m if r['previously_selected']=='False')==[162,1434]
assert all(int(r['half_a'])+int(r['half_b'])==int(r['held_hits']) for r in a)
assert len([s for s in read('candidates') if s['train_hits']=='0' and int(s['held_hits'])>0])==19
cost=0
for q in read('primary'):
    n,g=key(q)
    packet=base/'plans'/f'{n}_{g}'
    request=json.loads(packet.with_suffix('.input.json').read_text())
    profile=json.loads(request['messages'][0]['content'].splitlines()[-1])
    assert set(profile)=={'table','training_size','variables','options'} and len(profile['options'])==10
    assert not any(k in json.dumps(profile) for k in ('PAY_0','BILL_AMT1','PAY_AMT1','income','default','Revenue','PageValues','hidden','held'))
    response=json.loads(packet.with_suffix('.output.json').read_text())
    assert 'gpt-4.1-mini' in response['model']
    cost+=response['cost']
    plans=response['plans']
    assert len({d['triple'] for d in plans})==3
    rows=[r for r in a if key(r)==key(q)]
    assert len(rows)==3 and num(rows,'n')==3000
    for s in rows:
        plan=plans[int(s['rank'])-1]
        o=profile['options'][plan['triple']]
        assert plan['triple']==s['triple'] and plan['model_pair'] in o['relations']
        assert int(s['train_hits'])==o['observed'] and s['forecast']==plan['test_change']
    for arm in ['basic','previous','matched','ours']:
        v=[s for s in read('scores') if key(s)==key(q) and s['arm']==arm]
        assert len(v)==3
        for k in ['coverage','precision','pair','unique']:avg(v,k,float(q[arm+'_'+k]))
        for s in v:
            assert isclose(float(s['coverage']),int(s['hit'])/int(s['held']))
            assert isclose(float(s['precision']),int(s['close'])/3000)
assert isclose(cost,.0182476) and cost<=.15
for k,val in [('ours_coverage',.22872),('previous_coverage',.16451),('basic_coverage',.08614),('matched_coverage',.131625),('ours_precision',.312615)]:avg(read('primary'),k,val)
for k,val in [('ours_coverage',.79342),('matched_coverage',.49278),('ours_equal_coverage',.45910),('matched_equal_coverage',.49454)]:avg(m,k,val)
avg(read('contribution'),'assigned_coverage',.12350)
avg(read('balanced_relations'),'matched_error',.10742)
avg(read('balanced_relations'),'generated_error',.07411)
for s in read('gen'):assert int(s['generated'])==3000 and int(s['n'])>0
t=read('delivery')
assert num(t,'rows')==135000 and len({r['file'] for r in t})==45
for s in t:assert int(s['rows'])==sum(int(s[k]) for k in ['retained','from_other_seeds','extra_draws'])
assert not any(num(t,k) for k in ['full_match','input_match','within_file_repeat'])
assert num(read('duplicates'),'full_match')==3630
assert num(read('duplicates'),'input_match')==4432
u=[s for s in read('utility_primary') if s['scope']=='집단별']
w=[s for s in u if s['won']=='True']
assert len(w)==3 and all(float(s['type1_lo'])<=0<=float(s['type1_hi']) for s in w)
for row in u:
    sizes=[x for x in read('utility_seeds') if key(x)==key(row) and x['scope']=='집단별' and x['arm']!='실측만']
    for seed in ('101','202','303'):assert len({z['added'] for z in sizes if z['seed']==seed})==1
assert (base/'SJDS_meeting.pdf').read_bytes().startswith(b'%PDF-')
with zipfile.ZipFile(base/'SJDS_tables.xlsx') as z:assert z.testzip() is None and sum(k.startswith('xl/worksheets/sheet') for k in z.namelist())==23
assert len(list((base/'figures').glob('*.png')))==22
print('Verified 15 splits, 45 scenarios, 14 missing groups, 135000 rows, 30 tasks, 22 figures, 23 sheets, $%.7f'%cost)
