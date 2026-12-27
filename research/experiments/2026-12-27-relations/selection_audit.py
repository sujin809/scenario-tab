"""Post-hoc candidate-selection audit. No additional generation or model calls."""
import csv
import json
import sys
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
RES = HERE / 'results'


def read(name):
    with (RES / name).open() as f:
        return list(csv.DictReader(f))


def groups():
    candidates = read('candidates.csv')
    for row in read('splits.csv'):
        name, fold = row['dataset'], row['fold']
        fn = HERE / 'plans' / f'{name}_{fold}.input.json'
        packet = json.loads(json.loads(fn.read_text())['messages'][0]['content'].splitlines()[-1])
        opts = packet['options']
        response = json.loads(fn.with_suffix('').with_suffix('.output.json').read_text())
        model = [p['triple'] for p in response['plans']]
        stats = list(opts)[:3]
        # Neither of these lists uses the evaluation counts.
        refs = {r['triple']: r for r in candidates if r['dataset']==name and r['fold']==fold}
        assert len(opts)==len(refs)==10 and len(set(model))==3
        assert all(int(refs[k]['train_hits'])==v['observed'] for k,v in opts.items())
        assert set(model)=={k for k in refs if refs[k]['selected']=='True'}
        yield name, int(fold), row, refs, [('통계 순서',stats),('GPT',model)]


def count_rows():
    from proposal import SRC, pd, library, states, load, select
    out=[]
    for n,g,row,refs,methods in groups():
        t=load(n,g)
        c=library(n,t)
        p=select(n,t)
        inp=json.loads((HERE/'plans'/f'{n}_{g}.input.json').read_text())
        expected=json.loads(inp['messages'][0]['content'].splitlines()[-1])
        assert p==expected and list(p['options'])==list(expected['options'])
        h=pd.read_pickle(SRC/n/f'hidden{g}.pkl')
        assert len(h)==int(row['held'])
        matches={k:set((states(h,c,k)==7).nonzero()[0]) for k in refs}
        assert all(len(s)==int(refs[k]['held_hits']) for k,s in matches.items())
        for method,chosen in methods:
            unseen=[k for k in chosen if int(refs[k]['train_hits'])==0]
            out.append(dict(dataset=n,group=row['group'],method=method,held=len(h),
                            all_hits=sum(bool(matches[k]) for k in chosen),
                            absent=len(unseen),confirmed=sum(bool(matches[k]) for k in unseen),
                            distinct_held=len(set().union(*(matches[k] for k in unseen)))))
        if n=='Credit' and g==2:
            assert len(matches['idle5+idle2+zero4'] & matches['idle5+idle2+zero3'])==1212
            assert matches['full4+idle3+zero5']==matches['full5+idle3+zero5']
            assert len(matches['full5+idle3+zero5'])==79
            assert ((t.PAY_6=='no consumption') & (t.PAY_3=='no consumption') & (t.BILL_AMT5==0)).sum()==37
    with (HERE/'selection.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(out)


def check():
    with (HERE/'selection.csv').open() as f:
        data=list(csv.DictReader(f))
    assert len(data)==30
    for name,fold,row,refs,methods in groups():
        for method,chosen in methods:
            unseen=[k for k in chosen if int(refs[k]['train_hits'])==0]
            item,=[r for r in data if (r['dataset'],r['group'],r['method'])==(name,row['group'],method)]
            assert int(item['all_hits'])==sum(int(refs[k]['held_hits'])>0 for k in chosen)
            assert len(unseen)==int(item['absent'])==int(item['confirmed'])
            assert max([0]+[int(refs[k]['held_hits']) for k in unseen])<=int(item['distinct_held'])<=min(int(row['held']),sum(int(refs[k]['held_hits']) for k in unseen))
    for method in ('통계 순서','GPT'):
        for n in ('Adult','Credit','Shoppers','All'):
            rows=[r for r in data if r['method']==method and (n=='All' or r['dataset']==n)]
            print(method,n,*[sum(int(r[k]) for r in rows) for k in ('all_hits','confirmed','distinct_held')],
                  round(mean(int(r['distinct_held'])/int(r['held']) for r in rows),6))


if __name__=='__main__':
    if '--recount' in sys.argv:count_rows()
    check()
