"""Does adding synthetic rows help predict real next-month defaults within the absent group?"""
import sys,json
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from split import dataset
from common_eval import view,regions,match,synth,learner,ranking,SEEDS

def inputs(a,enc):
    nominal=['SEX','MARRIAGE','EDUCATION']
    p=a.drop(columns=['default']+nominal).copy()
    for k in ('PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6'):
        num=p[k].str.extract(r'^(\d+)',expand=False)
        p[k]=num.fillna(p[k].map({'no consumption':'-2','paid in full':'-1','revolving credit (minimum paid)':'0'})).astype(float)
    summary=view('default',a.drop(columns='default')).drop(columns=['age','limit'])
    x=np.column_stack([p,enc.transform(a[nominal]),summary]).astype(np.float32)
    assert np.isfinite(x).all()
    return x,a['default'].eq('yes').to_numpy().astype(np.int32)

def bootstrap(y,probs,rng,B=2000):
    # Reuse the same resampled customers in every arm, re-rank the sampled pool.
    # Fixed row-independent tie order on *original* ensemble scores.
    n=len(y); k=n//10
    ranks={}; ysort={}
    tie=rng.random(n)
    for arm,p in probs.items():
        order=np.lexsort((tie,-p))
        inv=np.empty(n,np.int32);inv[order]=np.arange(n)
        ranks[arm]=inv;ysort[arm]=y[order]
    out={key:[] for key in probs}
    for first in range(0,B,50):
        ix=rng.integers(0,n,size=(min(50,B-first),n),dtype=np.int32)
        for arm,r in ranks.items():
            selected=np.partition(r[ix],k-1,axis=1)[:,:k]
            out[arm].extend(ysort[arm][selected].sum(axis=1))
    return {a:np.array(u) for a,u in out.items()}

def run(base,out):
    meta,real,group,_=dataset(base)
    totals=[];perseed=[];ci=[];scope=[]
    for g in range(1,6):
        tr=real[group!=g].reset_index(drop=True); te=real[group==g].reset_index(drop=True)
        folder=base/f'C{g}'
        spec=json.loads((base/f'context_{g}.json').read_text())
        enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False).fit(tr[['SEX','MARRIAGE','EDUCATION']])
        x,y=inputs(tr,enc);h,truth=inputs(te,enc)
        extra={};cards=[item['conditions'] for item in spec['selected']]
        a,b=[regions(view('default',q.drop(columns='default')),spec['cuts']) for q in (tr,te)]
        refs=[]
        for card,spec_card in zip(cards,spec['selected']):
            assert not match(a,card).any()
            rp=[np.flatnonzero(match(a,dict(pair))) for pair in combinations(card.items(),2)]
            assert list(map(len,rp))==spec_card['pair_n']
            refs.append(rp)
        for arm,file in [('T1','T1'),('T2','T2'),('T3','T3'),('context','credit_context')]:
            d,ids=synth(folder/(file+'.csv'),tr)
            extra[arm]=inputs(d,enc)
            if arm=='context':
                count=len(d)
                bins=regions(view('default',d.drop(columns='default')),spec['cuts'])
                assert all(match(bins.loc[ids==j],card).all() for j,card in enumerate(cards,1))
                card_ids=ids.to_numpy()
        assert count==[161,89,1200,1200,1200][g-1]
        test_masks=[match(b,c) for c in cards]
        union=np.any(test_masks,axis=0)
        masks={'all':np.ones(len(te),bool),'matched':union,'other':~union,'first':test_masks[0]}
        assert union.sum()==[10,0,452,1887,2920][g-1]
        for zone,m in masks.items():
            scope.append(dict(group=g,scope=zone,n=m.sum(),positives=truth[m].sum(),eligible=m.sum()>=100 and min(truth[m].sum(),(~truth[m].astype(bool)).sum())>=20))
        use=[row['scope'] for row in scope if row['group']==g and row['eligible']]
        scores={k:[] for k in ['real','random','pairs','T1','T2','T3','context']}
        for s in SEEDS:
            rand=np.random.default_rng(s+g*1000)
            for arm in scores:
                if arm=='real':xx,yy=x,y
                else:
                    if arm=='random':
                        sub=rand.integers(0,len(x),count)
                        v,w=x[sub],y[sub]
                    elif arm=='pairs':
                        # For every synthetic row, choose one of its three supporting pairs, then a real record uniformly.
                        sub=np.array([rand.choice(refs[j-1][rand.integers(3)]) for j in card_ids])
                        v,w=x[sub],y[sub]
                    else:
                        v,w=extra[arm]
                        if count<len(w):
                            sel=rand.choice(len(w),count,replace=False)
                            v,w=v[sel],w[sel]
                    assert len(w)==count
                    xx,yy=np.vstack([x,v]),np.r_[y,w]
                clf=learner(s).fit(xx,yy)
                score=clf.predict_proba(h)[:,1].astype(float)
                scores[arm].append(score)
                for zone in use:
                    m=masks[zone]
                    perseed.append(dict(group=g,scope=zone,seed=s,arm=arm,**ranking(truth[m],score[m])))
        scores={a:np.mean(v,axis=0) for a,v in scores.items()}
        # Store only aggregate results for release.
        for zone in use:
            m=masks[zone];yy=truth[m]
            means={a:p[m] for a,p in scores.items()}
            rows={}
            for arm,pred in means.items():
                row=ranking(yy,pred)
                tie=int((np.partition(pred,-row['k10'])[-row['k10']]==pred).sum())
                rows[arm]=row
                totals.append(dict(group=g,scope=zone,arm=arm,train=len(tr),added=0 if arm=='real' else count,
                       **row,pred_rate=pred.mean(),gap=pred.mean()-yy.mean(),brier=np.mean((yy-pred)**2),cut_ties=tie))
            samples=bootstrap(yy,means,np.random.default_rng(917+g*20+use.index(zone)))
            for arm in means:
                if arm=='context':continue
                diff=samples['context']-samples[arm]
                lo,hi=np.quantile(diff,[.025,.975])
                ci.append(dict(group=g,scope=zone,reference=arm,n=len(yy),budget=len(yy)//10,
                       delta_hits=rows['context']['hits10']-rows[arm]['hits10'],lo=lo,hi=hi))
        print('C',g,'complete',count,use,flush=True)
        for key,rows in [('risk',totals),('risk_seeds',perseed),('risk_uncertainty',ci),('risk_scopes',scope)]:
            pd.DataFrame(rows).to_csv(out/(key+'.csv'),index=False)
if __name__=='__main__':
    run(*map(Path,sys.argv[1:3]))
