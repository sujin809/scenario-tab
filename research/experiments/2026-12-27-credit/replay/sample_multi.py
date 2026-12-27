"""Lock the five ranked designs before any holdout comparison. No paid API calls here."""
from design import *
from method import cfg,threshold,transitions
from time import sleep
ranks=['p1','p2','p3','p4','p5']
sarms=['type1','fixed',*ranks,'blend']
def read_designs(g):
    raw=json.loads(Path(f'plans/{g}_output.json').read_text())
    props=json.loads(raw['choices'][0]['message']['content'])['proposals']
    assert len(props)==len({(p['state'],p['band'],p['transition']) for p in props})==5
    return props
def stats(p,t):
    s,b,d=t
    a=s[p['state']];u=b[p['band']];v=d[p['transition']]
    score=(a.mean(1)+u.mean(1)+v.mean(1))/3.
    match=(a.sum(1)>=3)&(u.sum(1)>=3)&(v.sum(1)>=2)
    return score,match
def prepare_one(arg):
    g,seed=arg
    tr=pd.read_pickle(f'train/{g}.pkl')
    props=read_designs(g)
    assert json.loads(Path(f'plans/{g}_input.json').read_text())==payload(profile(tr))
    z=pd.read_pickle(f'pools/{g}_{seed}.pkl')
    p=np.load(f'pools/{g}_{seed}.npz')
    w=p['w'];key=p['key']
    feat=measurements(z);orig=measurements(tr)
    weights={'type1':w,'fixed':w*2.**transitions(z,threshold(tr))}
    indicators={};recs=[]
    for rank,plan in zip(ranks,props):
        score,match=stats(plan,feat)
        weights[rank]=w*16.**score
        indicators[rank]=(score,match)
    weights['blend']=np.mean([weights[r]/weights[r].mean() for r in ranks],axis=0)
    ids={arm:np.argsort(key/s)[:cfg['budget']] for arm,s in weights.items()}
    for arm,num in [('type1',1),('fixed',2)]:
        ref=pd.read_csv(f'gen/{g}_{seed}_type{num}.csv')
        pd.testing.assert_frame_equal(ref,z.iloc[ids[arm]].reset_index(drop=True),check_dtype=False)
    for rank,plan in zip(ranks,props):
        score,m=indicators[rank]
        a,b=stats(plan,orig)
        k=ids[rank]
        recs.append(dict(group=g,seed=seed,arm=rank,training=len(tr),train_match=b.sum(),pool_match=m.sum(),base_match=m[ids['type1']].sum(),
            selected_match=m[k].sum(),train_score=a.mean(),base_score=score[ids['type1']].mean(),selected_score=score[k].mean(),
            shared=len(np.intersect1d(ids['type1'],k))))
    for arm,i in ids.items():
        assert len(np.unique(i))==10000
        if arm in ranks+['blend']:
            z.iloc[i].to_csv(f'gen/{g}_{seed}_{arm}.csv',index=False)
    pd.DataFrame(recs).to_csv(f'saved/adherence{g}_{seed}.csv',index=False)
    np.savez(f'saved/draw{g}_{seed}.npz',**ids)
    print('sampled',g,seed,flush=True)
if __name__=='__main__':
    from multiprocessing import get_context
    with get_context('fork').Pool(2) as pool:
        jobs=[]
        for g in [4,0,1,2,3]:
            for seed in cfg['seeds']:
                for _ in range(360):
                    if Path(f'audit/dag{g}_{seed}.json').exists():break
                    sleep(2)
                jobs.append(pool.apply_async(prepare_one,((g,seed),)))
        for j in jobs:j.get()
    pd.concat([pd.read_csv(f'saved/adherence{g}_{s}.csv') for g in range(5) for s in cfg['seeds']]).to_csv('audit/adherence.csv',index=False)
