"""Measure Credit region conditions, frozen-centroid hit, 5-NN coverage, conditional label and held-group utility."""
from credit_context import *
from measure import tasks,project_cases

def evaluate(root,g):
    meta,t=load('default')
    y=np.load(root/'group.npy')
    tr=t[y!=g-1].reset_index(drop=True)
    te=t[y==g-1].reset_index(drop=True)
    folder=root/f'C{g}'
    regs=json.loads((root/f'context_{g}.json').read_text())
    details=json.loads((folder/'credit_context_log.json').read_text())
    assert details['cuts']==regs['cuts']
    assert [r['conditions'] for r in details['cards']]==[r['conditions'] for r in regs['selected']]
    x=pd.read_csv(folder/'credit_context.csv',dtype={k:str for k in tr.select_dtypes('object')},float_precision='round_trip')
    card=x.pop('uid')
    assert len(x) and x.notna().all().all()
    d=CreditContext(tr,meta)
    test_events=d.events(te)
    match=project_cases(test_events,regs['selected'])
    ok=np.zeros(len(x),bool)
    active=np.zeros(len(te),bool)
    cases=[]
    for i,r in enumerate(regs['selected'],1):
        cond=r['conditions']
        sub=card==i
        test=matches(test_events,cond)
        if sub.any():active|=test
        assert not matches(d.bin,cond).any()
        ok|=sub.values & matches(d.events(x),cond)
        cases.append(dict(group=g,card=i,n=int(sub.sum()),matched=int(test.sum()),
                   real_rate=te['default'][test].eq('yes').mean(),syn_rate=x['default'][sub].eq('yes').mean()))
    assert ok.all() and not violations(x,d.rules).any()
    pd.DataFrame(cases).to_csv(folder/'condition_eval.csv',index=False)
    v=view('default',t)
    space=Space(v)
    z=space.encode(v)
    model=fit(z,K,seed)
    assert (y==model.labels_).all()
    h=space.encode(view('default',x))
    hit=model.predict(h)==g-1
    q=z[y==g-1].astype(float)
    r=cKDTree(q).query(q,k=6)[0][:,5]
    dist=cKDTree(h[hit].astype(float)).query(q)[0] if hit.any() else np.full(len(q),np.inf)
    covered=dist<=r+1e-8
    a=pd.read_csv(root/'tasks.csv')
    raw=a.loc[(a.group==g)&(a.arm=='raw'),'auc'].item()
    u=next(tasks('default',tr,te,{'T2_context':x},meta,reference_auc=raw))
    out=dict(group=g,n=len(x),unique=len(x.drop_duplicates()),accepted=sum(j['accepted'] for j in details['cards']),
             proposals=sum(j['n'] for j in details['cards']),matched=int(match.sum()),active=int(active.sum()),
             hits=hit.sum(),hit=hit.mean(),covered=covered.sum(),coverage=covered.mean(),raw=raw,auc=u['auc'],delta=u['delta_auc'],ap=u['ap'],brier=u['brier'])
    print(out,flush=True)
    pd.DataFrame([out]).to_csv(folder/'context_eval.csv',index=False)

if __name__=='__main__':
    evaluate(Path(sys.argv[1])/'default',int(sys.argv[2]))
