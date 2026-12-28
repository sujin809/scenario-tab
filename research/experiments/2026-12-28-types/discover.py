"""Train-only B search. One obligatory language-derived anchor, no outcomes or held-out data."""
import os,itertools
import numpy as np
import pandas as pd
from aligned import h, direct, PLANS, rules
from tables import OUT
from pathlib import Path
R=Path(__file__).parent/'results'

def catalog(n,t):
    c,d=h.lexicon(n,t)
    fields={'Credit':{**{f'PAY_{i}':f'{10-i}월 연체' for i in range(2,7)},'LIMIT_BAL':'한도'},
        'Adult':{'workclass':'고용 형태','marital-status':'혼인','occupation':'직종','education':'학력','hours-per-week':'주당 근로시간'},
        'Shoppers':{'Month':'방문 월','Administrative':'계정 페이지 수','Informational':'정보 페이지 수',
             'ProductRelated':'상품 페이지 수','TrafficType':'유입 경로','Browser':'브라우저','OperatingSystems':'운영체제'}}
    for k,label in fields[n].items():
        for val,count in t[k].value_counts().sort_index().items():
            if count<50 or val=='?':continue
            if k.startswith('PAY_') and 'delay' not in val:continue
            if k=='ProductRelated' and val==0:continue
            if any(j==k and isinstance(cut,list) and cut==[val] for _,j,cut,_ in c.values()):continue
            pretty=val.split()[0]+'개월' if k.startswith('PAY_') else str(val)
            c[f'e_{k}_{val}']=(f'{label} {pretty}',k,[val],'a')
    if n=='Credit':
        for i in range(2,7):
            c[f'unpaid{i}']=(f'{10-i}월 납부액 0',f'PAY_AMT{i}',[0],'a')
    if n=='Adult':c.pop('unreported')
    return c,d

def find(n,g):
    t=h.clean(n,h.train(n,g))
    c,d=catalog(n,t)
    masks={k:h.mask(t[col],cut) for k,(_,col,cut,_) in c.items()}
    masks={k:v for k,v in masks.items() if min(v.sum(),len(t)-v.sum())>=50}
    key=list(masks)
    mat=np.stack(list(masks.values())).astype(float)
    ix={k:i for i,k in enumerate(key)}
    half=np.random.default_rng(1227).permutation(len(t))<len(t)//2
    cnt=np.stack([mat[:,m]@mat[:,m].T for m in [half,~half]]).astype(int)
    pairs=cnt.min(0)
    tags={'Browser','TrafficType','OperatingSystems'}
    # Rule out calendar-specific structural zeros with the prior five-analogue test.
    def analogues(u):
        rows=[c[k][1:3] for k in u]
        sizes=[]
        for shift in [-4,-3,-2,-1,1,2,3,4]:
            parts=[]
            for col,cut in rows:
                if col!='LIMIT_BAL':
                    suffix=int(col[-1])+shift
                    if not 2<=suffix<=6:break
                    col=col[:-1]+str(suffix)
                token=(col,str(cut))
                if token not in cache:cache[token]=h.mask(t[col],cut)
                parts.append(cache[token])
            if len(parts)==3:sizes.append(np.logical_and.reduce(parts).sum())
        return sum(sizes)
    cache={}
    out=[]
    for p in rules(n,g):
        omit=p['omit']
        fixed={d[p[j]][1] for j in 'xyz'}
        if direct(p):
            a=PLANS[n]
            fixed.update({a['measure'][0],a['forecast'][0]})
        anchors=h.concepts(n,c)[p['anchor']]
        eligible=[k for k in key if c[k][1] not in fixed]
        options={}
        for anchor in anchors:
            if anchor not in eligible or omit:continue
            ia=ix[anchor]
            subset=[k for k in eligible if c[k][1]!=c[anchor][1] and pairs[ia,ix[k]]>=5]
            m=mat[:,masks[anchor]]
            both=(m@m.T).astype(int)
            for b,e in itertools.combinations(subset,2):
                ib,ie=ix[b],ix[e]
                if pairs[ib,ie]<5 or both[ib,ie]>0:continue
                fields=frozenset(c[k][1] for k in (anchor,b,e))
                if len(fields)!=3 or len(fields&tags)>1:continue
                if n=='Credit' and sum(k.startswith('BILL_') for k in fields)>1:continue
                u=tuple(sorted([anchor,b,e]))
                if u in options:continue
                if n=='Credit' and analogues(u)<5:continue
                if n=='Credit' and direct(p) and any(c[k][1]=='PAY_4' and k!='roll4' for k in u):continue
                prev=not p['train_hits'] and set(u)==set(p['triple'].split('+'))
                support=cnt[:,[ia,ia,ib],[ib,ie,ie]]
                triple=p['triple'] if prev else '+'.join(u)
                options[u]=(not prev,-support.min(),-support.sum(),triple,fields)
        order=sorted(options.values())
        pool=[];seen=set()
        for item in order:
            if item[-1] not in seen:pool.append(item)
            seen.add(item[-1])
        pool+=[x for x in order if x not in pool]
        for r,item in enumerate(pool[:3] or [None],1):
            v=dict(dataset=n,fold=g,rank=p['rank'],source=p['situation'],anchor=p['anchor_label'],
                   options=len(order),position=r,reason=omit or ('후보 없음' if not order else ''))
            if item:
                alt,weak,total,triple,fields=item
                v.update(triple=triple,condition=' · '.join(c[k][0] for k in triple.split('+')),
                         smallest_half=-weak,all_pairs=-total,previous=not alt)
            out.append(v)
    return out
if __name__=='__main__':
    a=pd.DataFrame([r for n,g in h.JOBS for r in find(n,g)])
    a.to_csv(R/'search.csv',index=False)
    print(a[a.position==1][['dataset','fold','rank','options','condition','smallest_half']].to_string(index=False))
