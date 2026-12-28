"""Freeze one proposed parent/child pair per scenario using training rows only."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.preprocessing import OneHotEncoder
from aligned import direct,PLANS
from discover import catalog,h,rules
from tables import PARENTS,DB

ROOT=Path(__file__).resolve().parent
R=ROOT/'results'
OLD=ROOT.parent/'2026-12-28-types'/'results'
KEY=['branch','dataset','fold','rank']
BLOCK={'default','income','Revenue','PageValues','PAY_0','BILL_AMT1','PAY_AMT1'}

def parents(n,y):
    if n!='Credit':
        return PARENTS[DB[n]][y]
    # Direct inputs to the baseline transition, excluding September for validation.
    assert y in ('PAY_AMT2','PAY_AMT3')
    i=int(y[-1])
    return [f'PAY_{i}',f'PAY_{i+1}',f'BILL_AMT{i+1}',f'PAY_AMT{i+1}','LIMIT_BAL']+(['PAY_2'] if i==3 else [])

def legal(n,x,y):
    order=list(PARENTS[DB[n]])
    if n=='Credit':
        order += [f'{v}{i}' for i in range(6,1,-1) for v in
                  (['BILL_AMT','PAY_AMT'] if i==6 else ['PAY_AMT','BILL_AMT'])]
    return (x not in BLOCK and y not in BLOCK and x in order and y in order
            and order.index(x)<order.index(y))

def design(t,cols):
    # Coarse parent controls, used only by the decision model. No synthetic or test rows.
    z=pd.DataFrame(index=t.index)
    for k in cols:
        a=t[k]
        if a.dtype.kind in 'ifu' and a.nunique()>12:
            z[k]=np.searchsorted(np.unique(np.r_[0.,np.quantile(a,[.25,.5,.75])]),a)
        else:z[k]=a
    return OneHotEncoder(handle_unknown='ignore').fit_transform(z)

def slope(z,x,y,mask,fixed=None):
    # Offset logistic regression. Only the tested coefficient is fixed under the null.
    m=z[mask]
    a,b=x[mask],y[mask]
    def fn(u):
        r=u[1:-1]
        coef=u[-1] if fixed is None else fixed
        eta=u[0]+m@r+a*coef
        err=expit(eta)-b
        loss=(np.logaddexp(0,eta)-b*eta).sum()+.5*(u[1:]@u[1:])
        grad=np.r_[err.sum(),m.T@err+r,err@a+coef if fixed is None else u[-1]]
        return loss,grad
    opt=minimize(fn,np.zeros(z.shape[1]+2),jac=True,method='L-BFGS-B',options={'maxiter':400})
    if not opt.success:raise RuntimeError(opt.message)
    u=opt.x
    v=u[-1] if fixed is None else fixed
    return v,u[0]+z@u[1:-1]+x*v

def assess(frame,c,d,p,a):
    n=a.dataset
    _,x,cx=d[p['x']]
    _,y,cy=d[p['y']]
    if direct(p):
        plan=PLANS[n]
        x,y=plan['target'][0],plan['measure'][0]
    pa=parents(n,y)
    record=dict(dataset=n,fold=a.fold,rank=a.rank,branch=a.branch,source=a.source,
                condition=a.condition,parent=x,child=y,prior_inputs=' + '.join(pa),
                action='유지',reason=a.status,existing=x in pa,shift=0.,
                direction=p['direction'] if not direct(p) else 'matched',
                relationship=a.question,x_event=d[p['x']][0] if not direct(p) else plan['target'][0],
                y_event=d[p['y']][0] if not direct(p) else plan['measure'][0])
    if not legal(n,x,y) or y in {c[k][1] for k in a.triple.split('+')}:
        return dict(record,reason='생성 순서 또는 고정 조건 충돌')
    if direct(p):
        return dict(record,reason='층별 비교 유지')
    if a.status!='방향 일치':
        return record
    state=h.states(frame,c,a.triple)
    refs=np.isin(state,[3,5,6])
    code=h.code(frame,d,p['relation'])
    xv=(code//2).astype(float)
    yv=(code%2).astype(float)
    assert np.array_equal(xv,h.mask(frame[x],cx))
    assert np.array_equal(yv,h.mask(frame[y],cy))
    control=[k for k in pa if k!=x]
    assert not BLOCK.intersection(control+[x,y])
    z=design(frame,control)
    half=np.random.default_rng(1227).permutation(len(frame))<len(frame)//2
    record.update(refs=refs.sum(),center=xv[refs].mean())
    for part,train in [('a',half),('b',~half),('full',np.ones(len(frame),bool))]:
        learn=train&refs
        test=~train&refs
        if min(np.bincount(xv[learn].astype(int),minlength=2))<5 or len(np.unique(yv[learn]))<2:
            return dict(record,reason='절반 내 비교 부족')
        # Existing link: compare with a shared slope. New link: compare with no X.
        fixed=slope(z,xv,yv,train)[0] if x in pa else 0.
        _,null=slope(z,xv,yv,learn,fixed=fixed)
        beta,alt=slope(z,xv,yv,learn)
        record['diff_'+part]=beta-fixed
        if part=='full':
            record.update(shared_beta=fixed,local_beta=beta)
        else:
            def loss(v):
                return (np.logaddexp(0,v[test])-yv[test]*v[test]).mean()
            record['gain_'+part]=loss(null)-loss(alt)
    if min(record['gain_a'],record['gain_b'])<=0:
        return dict(record,reason='양쪽 검증에서 로그손실 개선 안 됨')
    sign=np.sign(record['diff_full'])
    if not all(sign*record['diff_'+k]>0 for k in ['a','b']):
        return dict(record,reason='기울기 변화 부호 불일치')
    if x in pa and sign!=(1 if p['direction']=='higher' else -1):
        return dict(record,reason='조건부 기울기와 가설 방향 충돌')
    # For absent links, the sign of a new conditional effect need not be the
    # sign of a change in the marginal risk difference. Report both separately.
    value=np.clip(record['diff_full'],-np.log(3),np.log(3))
    return dict(record,action='기존 계수 조정' if x in pa else '직접 연결 추가',
                reason='두 절반 검증 통과',shift=value)

def freeze():
    plans=pd.read_csv(OLD/'selected.csv')
    out=[]
    for (n,g),part in plans.groupby(['dataset','fold']):
        t=h.clean(n,h.train(n,g))
        c,d=catalog(n,t)
        c.update(h.lexicon(n,t)[0])
        for a in part.itertuples():
            p=rules(n,g)[a.rank-1]
            assert (h.states(t,c,a.triple)==7).sum()==a.train
            out.append(assess(t,c,d,p,a))
    tab=pd.DataFrame(out)
    assert len(tab)==72 and not tab.duplicated(KEY).any()
    tab.to_csv(R/'edge_decisions.csv',index=False)
    print(tab.groupby(['dataset','branch','action']).size())
    print(tab[tab['shift']!=0][['dataset','branch','fold','rank','parent','child','direction','gain_a','gain_b','shift']].round(5).to_string(index=False))

if __name__=='__main__':freeze()
