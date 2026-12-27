"""Verify public aggregates, the prompt boundary, and report completeness offline."""
import csv, json, zipfile, os
from pathlib import Path
from statistics import mean
from math import isclose
base=Path(__file__).resolve().parent
def read(k,folder=base):
    with (folder/'results'/f'{k}.csv').open() as f:return list(csv.DictReader(f))
def group(r):return r['dataset'],r['fold']
def key(r):return group(r)+(r['rank'],)
old=base.parent/'2026-12-27-relations'
def num(r,k):return int(float(r[k]))
for k,v in {'primary':15,'scores':135,'cases':45,'wording':45,'duplicates':45,'benchmark':12,'splits':15,'utility':150,
          'utility_primary':30,'utility_seeds':450,'summary':4,'detail':126,'detail_mean':42,'narrative':8,'observable':8,'strata':12,'unseen':90,'equal':162,'delivery':45}.items():
    assert len(read(k))==v,k
for k in ['splits','stability']:assert read(k)==read(k,old)
for a,b in zip(read('benchmark'),read('benchmark',old)):
    assert a['method']==b['method'] and a['dataset']==b['dataset']
    for k in ['pair','c2st','auc','f1']:assert isclose(float(a[k]),float(b[k]),abs_tol=1e-10)
    assert (a['method']=='Ours')==(a['source']=='rerun')
score=read('scores')
case=read('cases')
assert len(set(map(key,case)))==45
cost=0
for r in read('primary'):
    n,g=group(r)
    w=[v for v in case if group(v)==group(r)]
    assert len(w)==3 and sum(num(v,'allocation') for v in w)==3000
    path=base/'plans'/f'{n}_{g}'
    outputs={}
    for stage in ('propose','review'):
        payload=json.loads(path.with_suffix('.'+stage+'_input.json').read_text())
        assert len(payload['messages'])==1
        x=json.loads(payload['messages'][0]['content'].splitlines()[-1])
        assert x['table']==n
        assert not any(col in json.dumps(x) for col in ['PAY_0','BILL_AMT1','PAY_AMT1','PageValues','held_hits','hidden','labels1227'])
        if stage=='propose':
            assert set(x)=={'table','rows','markers','measures','association_points'}
            assert x['rows']==int(r['training'])
            assert all(len(v)==2 and 0<=v[1]<=100 for v in [*x['markers'].values(),*x['measures'].values()])
        else:
            assert set(x)=={'table','items'} and len(x['items'])==3
            for v,a in zip(x['items'],w):
                assert set(v)<=set('situation stakes anchor_label scenario status reason relation independent support'.split())
                assert v['scenario']==a['scenario']
        ans=json.loads(path.with_suffix('.'+stage+'.json').read_text())
        assert len(ans['plans'])==3 and 'gpt-4.1-mini' in ans['model']
        outputs[stage]=ans['plans']
        cost+=ans['cost']
    for a in w:
        for stage in outputs:
            item=outputs[stage][num(a,'rank')-1]
            assert all(a[k]==str(v) for k,v in item.items())
        assert bool(a['omit'])==(num(a,'allocation')==0)
        if num(a,'allocation'):
            assert min(num(a,b) for b in ['ab','ac','bc'])>=10 and num(a,'reference_hits')>0
            assert num(a,'lower_support')>=5 and min(float(a[k]) for k in ['gap_first','gap_second'])>0
            assert all(a[k]=='True' for k in ['plausible','compatible','reasoned'])
            if num(a,'held_hits')<20:assert not a['correct']
        else:assert not a['triple'] and not a['held_hits']
    for arm in ['basic','matched','ours']:
        vals=[v for v in score if group(v)==group(r) and v['arm']==arm]
        assert len(vals)==3
        for v in vals:
            assert isclose(float(v['coverage']),num(v,'hit')/num(r,'held'),abs_tol=1e-10)
            assert isclose(float(v['precision']),num(v,'close')/3000,abs_tol=1e-10)
        for k in ['coverage','precision','pair','unique']:
            assert isclose(mean(float(v[k]) for v in vals),float(r[arm+'_'+k]),abs_tol=1e-10)
    for k in ['basic_coverage','basic_precision']:
        p=next(a for a in read('primary',old) if group(a)==group(r))
        assert isclose(float(p[k]),float(r[k]),abs_tol=1e-10)
    assert (base/'figures'/f'{n}_shared_{int(g)+1}.png').stat().st_size>30000
assert cost<.15 and isclose(cost,.023624)
active=[r for r in case if num(r,'allocation')]
missing=[r for r in active if num(r,'train_hits')==0]
assert len(active)==41 and len(missing)==8 and all(num(r,'held_hits')>0 for r in missing)
assert sum(v['prior']=='True' and v['condition']=='세 조건' and v['arm']=='이번 생성' for v in read('detail_mean'))==7
assert len(read('changes'))==3*41
for row in read('summary'):
    def part(k):return [v for v in read(k) if row['dataset'] in ('전체',v['dataset'])]
    for k in ['basic_coverage','matched_coverage','ours_coverage','ours_precision','ours_unique']:
        assert isclose(float(row[k]),mean(float(v[k]) for v in part('primary')))
    for k in ['real_hits','repeat_hits','basic_hits','matched_hits','hits']:
        assert isclose(float(row[k]),mean(float(v[k]) for v in part('utility_primary') if v['scope']=='집단별'))
    assert num(row,'full_match')==sum(num(v,'full_match') for v in part('duplicates'))
assert sum(num(r,'replaced') for r in read('delivery'))==5759
assert all(not num(v,k) for v in read('delivery') for k in ['input_match','full_match','within_file_repeat'])
assert sum(num(v,'rows') for v in read('delivery'))==sum(num(v,'n') for v in read('duplicates'))==135000
for r in read('utility_primary'):
    same=[v for v in read('utility_seeds') if group(v)==group(r) and r['scope']==v['scope'] and v['arm']!='실측만']
    assert len(same)==12
    for seed in ['101','202','303']:assert len({num(v,'added') for v in same if v['seed']==seed})==1
    assert (r['won']=='True')==(num(r,'hits')>max(num(r,k+'_hits') for k in ['basic','real','matched','repeat']))
assert len(list((base/'figures').glob('*.png')))==19
assert (base/'SJDS_verified_UMAP.pdf').read_bytes().startswith(b'%PDF-')
with zipfile.ZipFile(base/'SJDS_verified_results.xlsx') as z:
    assert z.testzip() is None and len([v for v in z.namelist() if v.startswith('xl/worksheets/sheet')])==16
print('Verified 15 folds, 45 proposals, 41 executed, 135000 evaluation rows, 30 tasks, 19 maps, 16 sheets, cost',cost)
