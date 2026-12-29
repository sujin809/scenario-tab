"""Freeze linguistic cues before binding to training triples. No evaluation data."""
from pathlib import Path
from functools import lru_cache
import os
import numpy as np
import pandas as pd
from diversify import h, catalog, enumerate_candidates

HERE=Path(__file__).resolve().parent
WORK=Path(os.environ['COH'])
SOURCE=Path(os.environ['NEW'])


def proposals(n):
    new=pd.read_csv(HERE/'proposals.tsv',sep='\t').query('dataset==@n')
    older=pd.read_csv(HERE.parent/'2026-12-29-diverse/proposals/model.tsv',sep='\t').query('dataset==@n')
    lookup=new.set_index('anchor').context.to_dict()
    defaults={'Adult':'workclass marital-status occupation',
              'Credit':'roll full late idle','Shoppers':'VisitorType ProductRelated Administrative'}
    older['context']=[lookup.get(a,defaults[n]) for a in older.anchor]
    new['source']='이번 제안'
    older['source']='기존 제안'
    return pd.concat([new,older],ignore_index=True).fillna('').drop(columns='dataset').to_dict('records')


def bind(n,train):
    t=h.clean(n,train)
    c,d=catalog(n,t)
    pool,_,_=enumerate_candidates(n,t,proposals(n),[])
    first=np.random.default_rng(1227).permutation(len(t))<len(t)//2
    anchors=h.concepts(n,h.lexicon(n,t)[0])
    @lru_cache(None)
    def idx(k):
        return h.mask(t[c[k][1]],c[k][2])
    @lru_cache(None)
    def pair(x,y):
        return np.flatnonzero(idx(x)&idx(y))
    @lru_cache(None)
    def association(key):
        code=h.code(t,d,key)
        return code,[h.delta(h.cells(v)) for v in (code,code[first],code[~first])]
    valid=[]
    for p in pool:
        keys=p['triple'].split('+')
        # The second cue must be on a different column from the anchor.
        core=[k for k in keys if k in anchors[p['anchor']]]
        contexts=p['context'].split()
        def matches(k):
            if n=='Credit':
                return any(k.rstrip('23456')==v for v in contexts)
            return c[k][1] in contexts
        links=[(a,b) for a in core for b in keys if b!=a and matches(b)]
        if not links:continue
        # Do not treat own-child status as independent of a fixed spouse status.
        if n=='Adult' and p['extra']=='family' and any(
                k=='married' or 'Married-civ-spouse' in k for k in keys):continue
        a,b,e=keys
        groups=[pair(a,b),pair(b,e),pair(a,e)]
        ids=np.concatenate(groups)
        code,base=association(p['relation'])
        hist=h.cells(code[ids])
        if hist.sum(1).min()<10 or hist.sum(0).min()<5:continue
        sign=1 if p['direction']=='higher' else -1
        def change(ii,j):
            return sign*(h.delta(h.cells(code[ii]))-base[j])
        gaps=[change(ii,j) for j,ii in enumerate((ids,ids[first[ids]],ids[~first[ids]]))]
        if not np.isfinite(gaps).all() or min(gaps)<=0:continue
        agree=sum(change(ii,0)>0 for ii in groups)
        stable=min(gaps)*min(hist.sum(1))/(min(hist.sum(1))+50)
        # Favor stable evidence across references, then avoid arbitrary codes.
        proxy=len(p['fields']&{'TrafficType','Browser','OperatingSystems'})
        valid.append(dict(**p,anchor_key=links[0][0],context_key=links[0][1],
                          agree=int(agree),robust=float(stable),proxy=proxy))
    return valid,len(pool)


def stream(valid):
    accepted=[]
    while valid:
        def priority(p):
            fields={a['fields'] for a in accepted}
            seen={a['anchor'] for a in accepted}
            spec=set(p['triple'].split('+'))
            overlap=max((len(spec&set(a['triple'].split('+'))) for a in accepted),default=0)
            return (p['anchor'] in seen,p['fields'] in fields,overlap>=2,p['proxy'],
                    -p['agree'],-p['smallest_half'],-p['robust'],p['rank'],p['triple'])
        candidate=min(valid,key=priority)
        valid.remove(candidate)
        take=yield candidate
        if take:
            accepted.append(candidate)
            valid=[p for p in valid if p['triple']!=candidate['triple']]


if __name__=='__main__':
    from split_data import FOLDS
    for n,g in FOLDS:
        v,count=bind(n,pd.read_pickle(SOURCE/f'{n}_{g}/train.pkl'))
        print(n,g,count,len(v),len(set(p['anchor'] for p in v)),flush=True)
