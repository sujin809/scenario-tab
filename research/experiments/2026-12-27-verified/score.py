"""Lock all generated samples before evaluation. Geometry in the original X representation."""
from hypotheses_first import *
from tables import raw,observed,Space
from recovery import LABELS,discretize,compare
from evaluate import geometry
from collisions import keyed,flags,schema
from scipy.spatial import cKDTree
from multiprocessing import get_context
import shutil

def run(job):
    n,g=job
    folder=OUT/n/f'fold{g}'
    t=train(n,g)
    real=raw(n)
    groups=np.load(SRC/n/'labels1227.npy')
    hidden=real[groups==g].reset_index(drop=True)
    assert t.equals(real[groups!=g].reset_index(drop=True))
    assert hidden.equals(pd.read_pickle(SRC/n/f'hidden{g}.pkl'))
    meta=dict(dataset=n,fold=g,group=LABELS[n][g],training=len(t),held=len(hidden))
    c,d=lexicon(n,t)
    a=pd.read_csv(folder/'gen.csv').fillna('')
    parts=a.loc[a.allocation>0,'rank'].tolist()
    frames={}
    for seed in SEEDS:
        for arm,tag in [('basic','0'),('matched','match1'),('ours','1')]:
            frames[seed,arm]=pd.read_pickle(folder/f'{seed}_{tag}.pkl')
        for j in parts:
            frames[seed,'control'+str(j)]=pd.read_pickle(folder/f'{seed}_control{j}.pkl')
            frames[seed,j]=pd.read_pickle(folder/f'{seed}_part{j}.pkl')
    for j in parts:frames[0,j]=pd.read_pickle(folder/f'matches{j}.pkl')
    geo,z,ok,h,r=geometry(n,SRC/n,real,g,list(frames.values()))
    info=dict(zip(frames,geo))
    idx=dict(zip(frames,np.split(np.arange(len(z)),np.cumsum(list(map(len,frames.values())))[:-1])))
    unseen=[]
    for seed in SEEDS:
        missing=a[(a.train_hits==0)&(a.allocation>0)]
        for arm in ('matched','ours'):
            if arm=='ours':
                ix=[idx[seed,j] for j in missing['rank']]
            else:
                # Mixture controls were permuted. Recover membership of the actual
                # allocated controls by their stored pre-shuffle parts (see frames).
                ix=[idx[seed,'control'+str(j)] for j in missing['rank']]
            points=np.concatenate(ix) if ix else np.empty(0,int)
            pts=z[points[ok[points]]]
            hits=(cKDTree(pts).query(h)[0]<=r+1e-8).sum() if len(pts) else 0
            unseen.append(dict(**meta,arm=arm,seed=seed,allocated=len(points),covered=hits,coverage=hits/len(h)))
    pd.DataFrame(unseen).to_csv(folder/'unseen.csv',index=False)
    cols=[k for k in t if k not in [TARGET[n],'PageValues',*FUTURE]]
    realcode,*others=discretize(t,[hidden,*frames.values()],cols)
    codes=dict(zip(frames,others))
    measured=[];cases=[];fair=[];dups=[]
    whole=schema(n)
    pred=[k for k in whole if k!=TARGET[n]]
    reference=keyed(whole)
    inputs=keyed(whole[pred])
    hist=keyed(t[whole.columns])
    test=keyed(hidden[whole.columns])
    for seed in SEEDS:
        for arm in ['basic','matched','ours']:
            key=(seed,arm)
            _,tv=compare(codes[key],realcode,range(len(cols)))
            measured.append(dict(**meta,arm=arm,seed=seed,pair=tv,**info[key]))
        s=frames[seed,'ours']
        assert list(s)==list(whole) and s.shape[0]==N
        dups.append(dict(**meta,seed=seed,n=N,full_match=flags(s,reference).sum(),input_match=flags(s[pred],inputs).sum(),
                    train_match=flags(s,hist).sum(),hidden_match=flags(s,test).sum(),repeat=s.duplicated(pred).sum()))
    rng=np.random.default_rng(27)
    for p in a.to_dict('records'):
        j=p['rank']
        if not p['allocation']:
            cases.append(dict(**meta,**{k:v for k,v in p.items() if k not in meta},held_hits=np.nan))
            continue
        pos=np.flatnonzero(states(hidden,c,p['triple'])==7)
        rec=dict(**meta,**{k:v for k,v in p.items() if k not in meta},held_hits=len(pos))
        query=hidden.iloc[pos]
        def rate(f):
            _,col,cut=d[p['z']]
            return mask(f[col],cut).mean() if len(f) else np.nan
        def relation(f):return delta(cells(code(f,d,p['x']+'/'+p['y'])))
        rec.update(base_rate=rate(t),held_rate=rate(query),held_D=relation(query))
        if p['valid_check'] and len(pos)>=20:
            rec['correct']=(rec['held_rate']-rec['base_rate'])*(1 if p['check']=='higher' else -1)>0
        cases.append(rec)
        if not p['allocation']:continue
        ref=frames[0,j]
        s=pd.concat([frames[b,j] for b in SEEDS],ignore_index=True)
        assert (states(s,c,p['triple'])==7).all() and (states(ref,c,p['triple'])==7).all()
        rec.update(generated_rate=rate(s),matched_rate=rate(ref),generated_D=relation(s),matched_D=relation(ref))
        if not len(pos):continue
        remove={c[k][1] for k in p['triple'].split('+')}
        if not p['skip_change']:remove.update({d[p[k]][1] for k in 'xy'})
        ix=[i for i,k in enumerate(cols) if k not in remove]
        def score(key,sel):
            u=idx[key][sel]
            points=z[u[ok[u]]]
            cov=(cKDTree(points).query(h[pos])[0]<=r[pos]+1e-8).mean() if len(points) else 0
            _,tv=compare(codes[key][sel],realcode[pos],ix)
            return cov,tv
        for seed in SEEDS:
            m=min(len(ref),p['allocation'])
            for arm,key in [('matched',(0,j)),('ours',(seed,j))]:
                samples=np.array([score(key,rng.choice(len(frames[key]),size=m,replace=False)) for _ in range(10)])
                fair.append(dict(**meta,rank=j,seed=seed,arm=arm,equal_n=m,equal_coverage=samples[:,0].mean(),equal_pair=samples[:,1].mean()))
    for tag,items in [('scores',measured),('cases',cases),('equal',fair),('duplicates',dups)]:
        pd.DataFrame(items).to_csv(folder/(tag+'.csv'),index=False)
    print(n,g,len(parts),flush=True)
if __name__=='__main__':
    import summarize as su
    su.RES=RES
    with get_context('fork').Pool(2) as pool:list(pool.imap_unordered(run,JOBS))
    for tag in ['scores','cases','equal','duplicates','changes','unseen']:su.collect(tag)
    keys=['dataset','fold','group','training','held']
    raw_scores=pd.read_csv(RES/'scores.csv')
    m=raw_scores.groupby(keys+['arm'],as_index=False).mean(numeric_only=True)
    p=su.wide(m,keys,['coverage','precision','pair','unique','distinct_rows'],m[keys].drop_duplicates(),'primary')
    print(p.groupby('dataset').mean(numeric_only=True).round(4).to_string())
