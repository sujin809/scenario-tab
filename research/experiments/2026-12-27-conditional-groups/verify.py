"""Check aggregate evidence without access to row files, credentials, or nonstandard packages."""
from pathlib import Path
import csv,json,zipfile
from math import isclose
from statistics import mean, median
HERE=Path(__file__).resolve().parent
LAST=HERE.parent/'2026-12-27-interaction'
def read(k,base=HERE):
    with (base/'results'/(k+'.csv')).open() as f:return list(csv.DictReader(f))
def key(r):return r['dataset'],r['fold']
def group(r):return (*key(r),r['rank'])
def near(x,y):assert isclose(float(x),float(y),abs_tol=1.e-9),(x,y)
def avg(data,k):return mean(float(x[k]) for x in data)
for k,n in dict(splits=15,benchmark=12,stability=3,gen=135,means=135,scores=405,checks=540,forecast=180,
    fair=900,screen=15,support=45,reach=45,separation=60,primary=15,utility=450,utility_primary=30,utility_seeds=1350).items():
    assert len(read(k))==n,(k,len(read(k)))
assert read('splits')==read('splits',LAST)
assert read('benchmark')==read('benchmark',LAST)
assert {r['method'] for r in read('benchmark')}=={'Ours','CTGAN','TVAE','TabDDPM'}
cost=0.
for r in read('splits'):
    name,g=key(r)
    fn=HERE/'plans'/f'{name}_{g}'
    req=json.loads(fn.with_suffix('.input.json').read_text())
    ans=json.loads(fn.with_suffix('.output.json').read_text())
    p=json.loads(req['messages'][0]['content'].splitlines()[-1])
    assert p['rows']==int(r['training']) and name==p['table']
    assert set(p)=={'table','rows','options','checks','training_rates_pct'}
    assert all(s not in json.dumps(p) for s in ('PAY_0','PAY_AMT1','BILL_AMT1','income','Revenue','default','PageValues','held','hidden'))
    assert len(ans['plans'])==len({s['triple'] for s in ans['plans']})==3
    cost+=ans['cost']
    for j,a in enumerate(ans['plans'],1):
        opt=p['options'][a['triple']]
        assert min(opt['only_two'])>=10 and opt['observed']<opt['expected']
        if name=='Credit' and not opt['observed']:assert sum(opt['same_pattern_other_start_counts'])>=5
        rec,=[v for v in read('support') if group(v)==(name,g,str(j))]
        assert all(a[k]==rec[k] for k in a)
        assert ' · '.join(opt['events'])==rec['scenario'] and opt['observed']==int(rec['train_hits'])
        assert int(rec['reference'])==90000 and int(rec['reference_hits'])>0
near(cost,.0148468)
assert cost<.15
gen=read('gen')
assert len({(*group(r),r['seed']) for r in gen})==135
assert all(int(r['generated'])==3000<=int(r['eligible'])<=int(r['proposed']) for r in gen)
for r in read('mix'):near(sum(float(r[x]) for x in ['ab','ac','bc']),1)
for r in read('scores'):
    near(r['coverage'],int(r['hit'])/int(r['held']))
    near(r['precision'],int(r['close'])/3000)
    if r['arm']!='Type 1':assert int(r['target_rows'])==3000
    if int(r['held_hits']):
        near(r['target_coverage'],float(r['target_hits'])/int(r['held_hits']))
    else:assert not r['target_coverage']
a=read('primary')
z=[r for r in a if int(r['train_hits'])==0]
assert len(z)==10 and all(int(r['held_hits'])>0 for r in z)
assert all(int(r['basic_hits'])>0 and int(r['reference_hits'])>0 for r in a)
assert sum(float(r['target_coverage'])>float(r['resample_target_coverage'])+1e-9 for r in z)==9
assert sum(float(r['equal_target_coverage'])>float(r['equal_basic_target_coverage'])+1e-9 and
           float(r['equal_target_pair'])<float(r['equal_basic_target_pair']) for r in z)==4
for k,y in dict(target_coverage=95.79,resample_target_coverage=46.28,equal_target_coverage=46.18,equal_basic_target_coverage=46.28).items():
    near(round(avg(z,k)*100,2),y)
assert sum(float(r['coverage'])>float(r['basic_coverage']) for r in a)==6
for field,percentage in [('basic_coverage',8.61),('last_coverage',9.30),('coverage',16.45),('precision',56.72)]:
    near(round(avg(a,field)*100,2),percentage)
for key_name,value in [('basic_coverage',6.62),('coverage',3.76)]:
    near(round(100*median(float(r[key_name]) for r in a),2),value)
assert all(float(r['equal_n']) in range(8,283) for r in z)
forecasts=[r for r in read('forecast') if r['arm']=='Type 2' and r['rank']=='1' and int(r['held_hits'])]
assert len(forecasts)==26 and sum(float(r['forecast_correct']) for r in forecasts)==23
s=read('scores')
for r in a:
    for arm,pre in [('Type 1','basic_'),('조건 일치 재추출','resample_'),('Type 2','')]:
        subset=[j for j in s if key(r)==key(j) and j['arm']==arm and j['rank']=='1']
        assert len(subset)==3
        for k in ['coverage','precision','pair','unique']:near(avg(subset,k),r[pre+k])
    near(r['equal_n'],min(int(r['reference_hits']),3000))
    near(r['equal_n'],r['equal_basic_n'])
    if int(r['held_hits']):near(r['target_hits'],r['hits'])
    assert float(r['additional_99000'])<=float(r['additional_9000'])<=float(r['hits'])
bag={}
for r in read('utility_seeds'):
    if r['arm']!='실측만':bag.setdefault((*group(r),r['scope'],r['seed']),[]).append(int(r['added']))
assert len(bag)==270 and all(len(x)==4 and len(set(x))==1 for x in bag.values())
assert len(list((HERE/'figures').glob('*.png')))==23
assert (HERE/'SJDS_results.pdf').read_bytes().startswith(b'%PDF-')
with zipfile.ZipFile(HERE/'SJDS_tables.xlsx') as w:
    assert w.testzip() is None and len([n for n in w.namelist() if n.startswith('xl/worksheets/sheet')])==17
clean=read('delivery')
assert len(clean)==135 and sum(int(r['rows']) for r in clean)==405000
assert len({r['file'] for r in clean})==135
assert all(int(r['removed_real'])+int(r['removed_repeat'])==int(r['refilled']) and
    int(r['real_matches'])==int(r['feature_matches'])==int(r['within_table_duplicates'])==0 for r in clean)
assert sum(int(r['refilled']) for r in clean)==36001
assert sum(int(r['removed_real']) for r in clean)==14684
audit=read('collisions')
for n,k in [('Adult',11921),('Credit',0),('Shoppers',26)]:
    assert sum(int(r['any_real']) for r in audit if r['dataset']==n and r['rank']!='0')==k
for row in clean:
    source,=[r for r in audit if group(r)==group(row) and r['seed']==row['seed']]
    assert int(source['any_no_label'])==int(row['removed_real'])
for r in a:
    sub=[v for v in read('sensitivity') if key(v)==key(r)]
    assert len(sub)==6 and all(int(v['feature_matches'])==0 for v in sub if v['arm']=='전달용')
    near(avg([v for v in sub if v['arm']=='평가용'],'coverage'),r['coverage'])
q=[r for r in read('utility_primary') if r['scope']=='집단별']
assert sum(r['win_all']=='True' for r in q)==3
assert all(float(r['type1_lo'])<=0<=float(r['type1_hi']) for r in q)
print('Verified 15 splits, 45 proposals, 135 conditional tables, matched comparisons, 30 tasks, 23 figures, 17 sheets, $%.7f'%cost)
