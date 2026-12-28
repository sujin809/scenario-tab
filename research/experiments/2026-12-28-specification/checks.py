"""Recheck public aggregate results and measurement invariants; no personal data needed."""
import copy
import numpy as np
import pandas as pd
from specification import HERE, PREV, PLANS, make_view, by_stratum, calibrate, summarize, gate, confirm_binding


def check():
    toy=pd.DataFrame(dict(VisitorType=['New_Visitor']*3+['Returning_Visitor']*3,
                          ProductRelated=[1,1,2,1,1,3],ProductRelated_Duration=[1.,2.,0.,1.,3.,4.],
                          Informational=[0,0,0,1,1,1]))
    p=PLANS['Shoppers']
    draft=copy.deepcopy(p)
    draft['scope'].append(['Month','in',['Mar']])
    try:confirm_binding('Shoppers',draft)
    except ValueError:pass
    else:raise AssertionError('insertion of March')
    stats=summarize(by_stratum(make_view(toy,p)))
    assert len(stats)==1 and stats.iloc[0].prob==.375 and stats.iloc[0].extra==-1
    assert gate([.6,.7,.51],1)=='방향 일치'
    assert gate([.4,.4,.49],1)=='반대 방향'
    assert gate([.6,.4,.51],1)=='방향 불안정'
    assert gate([.6,np.nan,.51],1)=='비교 불가'
    for key,val in [('forecast',['ProductRelated_Duration','gt',0]),('match','Revenue'),
                    ('scope',[['Informational','gt',0]]),('scope',[['ProductRelated_Duration','gt',0]]),
                    ('extra_filter',['Month','in',['Mar']]),('match','PAY_0')]:
        bad=copy.deepcopy(p)
        bad[key]=val
        try:make_view(toy,bad)
        except ValueError:pass
        else:raise AssertionError(key)
    base={0:(np.array([0.,1.]),np.array([0.,1.]),2)}
    aim={0:(np.array([.75,.75]),np.array([0.,0.]),2)}
    note,b=calibrate(aim,base,1)
    assert np.isclose(b,np.log(3.)) and np.isclose(summarize(base,b).prob.item(),.75)
    assert calibrate(aim,{0:(np.array([.51]),np.array([0.]),1)},1)[0]=='후보로 구현 불가'
    for n,plan in PLANS.items():
        assert plan['source'] in (PREV/'hypotheses.tsv').read_text()
    audit=pd.read_csv(HERE/'previous_rules.csv')
    actual=pd.read_csv(PREV/'results/evidence.csv')
    executed=audit.merge(actual[['dataset','fold','rank','actual']],on=['dataset','fold','rank'],validate='1:1')
    assert len(executed)==45 and executed.actual.gt(0).sum()==41
    assert executed.query('actual>0').audit.value_counts().to_dict()=={'방향 일치':19,'반대 방향':16,'관계 조정 생략':6}
    t=pd.read_csv(HERE/'training.csv')
    e=pd.read_csv(HERE/'evaluation.csv')
    assert len(t)==len(e)==15 and len(t.merge(e,on=['dataset','fold','process'],validate='1:1'))==15
    assert t.status.value_counts().to_dict()=={'방향 일치':12,'반대 방향':2,'방향 불안정':1}
    assert (t.process=='후보로 구현 불가').sum()==5
    applied=t.process.eq('근거에 맞춰 조정')
    assert applied.sum()==7
    np.testing.assert_allclose(t.loc[applied,'common_goal'],t.loc[applied,'prob_after'])
    np.testing.assert_allclose(t.loc[~applied,'prob_before'],t.loc[~applied,'prob_after'])
    assert e.held_common.gt(0).sum()==14
    paired=e[e.process.eq('근거에 맞춰 조정') & e.held_common.gt(0)]
    assert len(paired)==6
    for a,b in [('before_err','after_err'),('before_extra_err','after_extra_err')]:
        assert sum(paired[a]>paired[b])==sum(paired[a]<paired[b])==3
    assert ((e.held_common<=e.held_target)&(e.ref_common<=e.held_reference)).all()
    v=pd.read_csv(HERE/'comparison.csv')
    assert len(v)==20 and not v.duplicated(['fold','reference']).any()
    d=v[v.group=='신규 방문 중심']
    assert d.new_visits.tolist()==[201,201,201,1267] and d.return_visits.tolist()==[9,9,1715,9594]
    assert (100*d.longer_with_half_ties).round(2).tolist()==[29.85,29.85,54.43,49.22]
    print('Verified score, ties, support, roles, direction, calibration, 45 prior cases and 15 pilot splits.')


if __name__=='__main__':
    check()
