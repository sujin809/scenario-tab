from tasks import *
from pairing import link
from method import threshold,transitions,cfg
import json
def load(s):return pd.read_csv('audit/'+s+'.csv')
def verify():
    t=table()
    y=np.load('hidden/cluster.npy')
    for r in load('split').itertuples():
        assert r.overlap==0 and r.training+r.held==len(t)
        tr=pd.read_pickle(f'train/{r.group}.pkl')
        te=pd.read_pickle(f'hidden/{r.group}.pkl')
        pd.testing.assert_frame_equal(tr,t[y!=r.group].reset_index(drop=True))
        pd.testing.assert_frame_equal(te,t[y==r.group].reset_index(drop=True))
        for s in cfg['seeds']:
            d=json.loads(Path(f'audit/dag{r.group}_{s}.json').read_text())
            assert threshold(tr)==d['threshold']
            for k in [1,2]:
                p=Path(f'gen/{r.group}_{s}_type{k}.csv')
                a=pd.read_csv(p)
                assert len(a)==10000 and a.notna().all().all() and list(a)==list(t)
                assert transitions(a,threshold(tr)).mean()==d['mean_scores'][k-1]
    assert load('split').held.sum()==30000
    # Invariance to hypothetical outcome changes
    t2=t.copy()
    for col in ['default','PAY_0','PAY_AMT1','BILL_AMT1']:t2[col]=t2[col].values[::-1]
    pd.testing.assert_frame_equal(behavior(t),behavior(t2))
    pd.testing.assert_frame_equal(historical(t,y),historical(t2,y))
    from utility import features
    assert np.array_equal(features(t),features(t2))
    assert np.array_equal(transitions(t,threshold(t)),transitions(t2,threshold(t2)))
    assert link(historical(t2,y))=={int(i):v for i,v in json.loads(Path('audit/mapping.json').read_text()).items()}
    e=load('events');h=load('hits');d=load('intervals');c=load('coverage')
    assert len(e)==25 and len(h)==e.evaluable.sum()*3
    assert len(c)==30 and (c.covered<=c.held).all() and (c.classified<=10000).all()
    assert (load('sizes').matched==load('sizes')[['type1','type2']].min(axis=1)).all()
    assert h.query('review == 100 and candidate').group.nunique()==5
    for r in h.itertuples():
        for key in ['real','repeat','type1','type2']:
            assert 0<=getattr(r,key)<=min(r.review,r.positives)
    for r in d.itertuples():
        m=h[(h.group==r.group)&(h.task==r.task)&(h.review==100)].iloc[0]
        assert m[r.arm]-m[r.reference]==r.delta
    print('Verified 5 splits, 30 synthetic tables, future-field invariance, 25 event combinations, all budgets and contrasts.')
if __name__=='__main__':verify()
