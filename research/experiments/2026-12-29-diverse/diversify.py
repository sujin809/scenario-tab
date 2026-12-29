"""Convert language hypotheses to missing triples on the training split only."""
from itertools import combinations
import json
import numpy as np
import pandas as pd
import expansion as ex
from discover import catalog, h
from diverse_prompts import NAMES, ROOT, HERE


def enumerate_candidates(n,t,plans,existing):
    t=h.clean(n,t)
    c,d=catalog(n,t)
    supported=h.concepts(n,h.lexicon(n,t)[0])
    masks={k:h.mask(t[f],cut) for k,(_,f,cut,_) in c.items()}
    cols={k:x for k,x in masks.items() if min(x.sum(),len(t)-x.sum())>=50}
    keys=list(cols)
    ids={k:i for i,k in enumerate(keys)}
    mat=np.stack(list(cols.values())).astype(float)
    half=np.random.default_rng(1227).permutation(len(t))<len(t)//2
    counts=np.stack([mat[:,m]@mat[:,m].T for m in (half,~half)]).astype(int)
    pair=counts.min(axis=0)
    tags={'Browser','TrafficType','OperatingSystems'}
    cache={}
    def analogues(triple):
        total=0
        for shift in [-4,-3,-2,-1,1,2,3,4]:
            parts=[]
            for key in triple:
                _,col,cut,_=c[key]
                if col!='LIMIT_BAL':
                    suffix=int(col[-1])+shift
                    if not 2<=suffix<=6:
                        break
                    col=col[:-1]+str(suffix)
                token=(col,str(cut))
                if token not in cache:
                    cache[token]=h.mask(t[col],cut)
                parts.append(cache[token])
            if len(parts)==3:
                total+=np.logical_and.reduce(parts).sum()
        return total
    old={tuple(sorted(triple.split('+'))) for triple in existing}
    candidates=[]
    triples={}
    for i,p in enumerate(plans,1):
        a=p['anchor']
        x,y=p['relation'].split('/')
        z=p['extra']
        reserved={d[k][1] for k in (x,y,z)}
        options={}
        for k in supported.get(a,[]):
            if k not in cols or c[k][1] in reserved:
                continue
            j=ids[k]
            valid=[u for u in keys if c[u][1] not in reserved|{c[k][1]} and pair[j,ids[u]]>=5]
            if k not in triples:
                sub=mat[:,cols[k]]
                triples[k]=sub@sub.T
            for b,e in combinations(valid,2):
                ib,ie=ids[b],ids[e]
                if pair[ib,ie]<5 or triples[k][ib,ie]>0:
                    continue
                u=tuple(sorted((k,b,e)))
                fields=frozenset(c[v][1] for v in u)
                if u in old or len(fields)!=3 or len(fields&tags)>1:
                    continue
                if n=='Credit' and (sum(v.startswith('BILL_') for v in fields)>1 or analogues(u)<5):
                    continue
                support=counts[:,[j,j,ib],[ib,ie,ie]]
                options[u]=dict(triple='+'.join(u),fields=fields,smallest_half=int(support.min()),
                                support=int(support.sum()),condition=' · '.join(c[v][0] for v in u))
        for v in options.values():
            candidates.append(dict(**p,rank=i,x=x,y=y,z=z,**v,options=len(options)))
    return candidates,old,c


def choices(n,t,plans,existing):
    candidates,old,c=enumerate_candidates(n,t,plans,existing)
    # Prefer new semantic anchors, new column sets and less redundant predicates.
    # A single anchor can supply at most one new scenario. Never inspect test points.
    used=[set(x) for x in old]
    fields=[frozenset(c[k][1] for k in u) for u in used]
    anchors=set()
    while candidates:
        def priority(v):
            u=set(v['triple'].split('+'))
            return (v['fields'] in fields, max((len(r&u) for r in used), default=0),
                    -v['smallest_half'],-v['support'],v['rank'],v['triple'])
        item=min(candidates,key=priority)
        candidates.remove(item)
        if item['anchor'] in anchors:
            continue
        take=yield item
        if take:
            used.append(set(item['triple'].split('+')))
            fields.append(item['fields'])
            anchors.add(item['anchor'])
            candidates=[p for p in candidates if p['triple']!=item['triple']]


def read_plans(n,g):
    path=HERE/'proposals'/f'{n}_{g}.json'
    if path.exists():
        return json.loads(path.read_text())['plans']
    common=pd.read_csv(HERE/'proposals/model.tsv',sep='\t')
    return common.loc[common.dataset==n].drop(columns='dataset').to_dict('records')


if __name__=='__main__':
    for n in NAMES:
        for g in range(5):
            t=h.train(n,g)
            base=ex.cards((n,g,0))
            gen=choices(n,t,read_plans(n,g),base.triple)
            item=next(gen,None)
            picked=[]
            while item and len(picked)<6:
                picked.append(item['anchor'])
                try:
                    item=gen.send(True)
                except StopIteration:
                    break
            print(n,g,'eligible',len(picked),picked,flush=True)
