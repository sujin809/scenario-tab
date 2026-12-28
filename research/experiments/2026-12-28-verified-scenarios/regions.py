"""Evaluate fixed samples in input space. No UMAP or target outcome enters these tests."""
import sys,time

from scipy.spatial import cKDTree
from sklearn.neighbors import NearestNeighbors
from frames import *
from tables import raw
import evaluate_types as bmetrics
from score import score
from verification import effect

def density(n,train,base,frames):
    # Fit the representation only on available training attributes.
    enc=Space(view(n,train))
    vec=lambda df:enc.encode(view(n,df)).astype(float)
    nn=NearestNeighbors(n_neighbors=30,algorithm='brute',n_jobs=1).fit(vec(base))
    cutoff=np.quantile(nn.kneighbors()[0][:,-1],.90)
    def classify(frame):
        return nn.kneighbors(vec(frame))[0][:,-1]>=cutoff if len(frame) else np.zeros(0,bool)
    return [classify(f) for f in frames]

def close(x,r,z):
    if not len(x) or not len(z):return np.zeros(len(x),bool)
    dist=NearestNeighbors(n_neighbors=1,algorithm='brute',n_jobs=1).fit(z).kneighbors(x)[0][:,0]
    return dist<=r

def compare(held_low,base,control,gen):
    missed=~base
    focus=held_low&missed
    return dict(held=len(held_low),held_low=held_low.sum(),missed=missed.sum(),
                low_missed=focus.sum(),low_control=(focus&control).sum(),low_generated=(focus&gen).sum(),
                added_control=(missed&control).sum(),added_generated=(missed&gen).sum())

def a_run(case):
    n,g,j=case['dataset'],case['fold'],case['rank']
    src=pilot.directory(case)
    train,held,query=pilot.split(case)
    control=pd.concat([pd.read_pickle(src/f'type1_{s}.pkl') for s in SEEDS],ignore_index=True)
    ref=pd.read_pickle(src/'type1_77123.pkl')
    base=ref.iloc[:10000]
    z=pd.concat([pd.read_pickle(src/f'scenario{s}.pkl') for s in SEEDS],ignore_index=True)
    assert len(z)==len(control)==9000
    lh,lc,lz=density(n,train,base,[held,control,z])
    # Use fifth OTHER neighbor in the full original outer-training table, including near non-members.
    original=pd.concat([held,train],ignore_index=True)
    enc=Space(view(n,original))
    vec=lambda f:enc.encode(view(n,f)).astype(float)
    x=vec(held)
    radius=NearestNeighbors(n_neighbors=6,algorithm='brute',n_jobs=1).fit(vec(original)).kneighbors(x)[0][:,-1]+1.e-8
    hit=lambda df:close(x,radius,vec(df))
    t1=hit(base)
    natural=hit(control)
    scenario=hit(z)
    result=compare(lh,t1,natural,scenario)
    result.update(dataset=n,branch='A',fold=g,rank=j,condition=case['condition'],
                  low_control_rate=lc.mean(),low_generated_rate=lz.mean(),
                  low_generated_from_low=(lh&~t1&hit(z[lz])).sum(),
                  low_control_from_low=(lh&~t1&hit(control[lc])).sum())
    p=rules(n,g)[j-1]
    m,e=effect(n,h.clean(n,train),held,p)
    result.update(actual_relation=m,actual_extra=e)
    old,details=score(case)
    return result,old,details

def b_run(n,g):
    train=h.train(n,g)
    real=raw(n)
    mask=np.load(h.SRC/n/'labels1227.npy')==g
    hidden=real[mask].reset_index(drop=True)
    src=h.SRC/n/f'fold{g}'
    folder_b=folder(n,g)/'B'
    base=pd.read_pickle(folder(n,g)/'base.pkl')
    extra=pd.read_pickle(src/'fresh.pkl').iloc[7000:].reset_index(drop=True)
    reference=pd.read_pickle(src/'reference.pkl')
    big=pd.concat([base,extra,reference],ignore_index=True)
    assert len(big)==110000
    control=extra.iloc[:9000]
    data=[]
    for a in plans(n,g).itertuples():
        query=b_query(n,train,a.triple)
        ix=np.flatnonzero(h.states(hidden,query,a.triple)==7)
        z=[pd.read_pickle(folder_b/f'{s}_part{a.rank}.pkl') for s in SEEDS]
        data.append((a,ix,z))
    combined=pd.concat([v for _,_,z in data for v in z],ignore_index=True)
    assert len(combined)==9000
    lh,lc,lz=density(n,train,base,[hidden,control,combined])
    enc=Space(view(n,real))
    vec=lambda f:enc.encode(view(n,f)).astype(float)
    allx=vec(real)
    x=allx[mask]
    r=cKDTree(x).query(x,k=[6])[0][:,0]+1e-8
    tree=cKDTree(allx) if n!='Adult' else NearestNeighbors(n_neighbors=15,algorithm='brute',n_jobs=1).fit(allx)
    def hit(mat,indices):
        # Majority rule coincides with the locked five-cluster evaluation.
        if not len(indices) or not len(mat):return np.zeros(len(indices),bool)
        near=cKDTree(mat).query_ball_point(x[indices],r[indices])
        eligible=np.zeros(len(mat),bool)
        loc=np.unique(np.concatenate(near).astype(int))
        if len(loc):
            vals,rev=np.unique(mat[loc],axis=0,return_inverse=True)
            k=tree.query(vals,k=15)[1] if n!='Adult' else tree.kneighbors(vals,return_distance=False)
            eligible[loc]=(mask[k].sum(axis=1)>=8)[rev]
        return np.array([eligible[idx].any() for idx in near])
    targets=np.unique(np.concatenate([ids for _,ids,_ in data]))
    def restrict(df):
        result=np.zeros(len(x),bool)
        result[targets]=hit(vec(df),targets)
        return result
    t1=restrict(base)
    big_hits=restrict(big)
    additional=restrict(control)
    assert not (t1&~big_hits).any()
    outputs=[]
    recovered=np.zeros(len(x),bool)
    repeated=recovered.copy()
    offset=0
    for a,ix,z in data:
        hits=np.vstack([hit(vec(v),ix) for v in z])
        done=hits.all(0)
        once=hits.any(0)
        recovered[ix]|=once
        repeated[ix]|=done
        end=offset+sum(map(len,z))
        sign=effect(n,h.clean(n,train),hidden.iloc[ix].reset_index(drop=True),rules(n,g)[a.rank-1])
        outputs.append(dict(dataset=n,branch='B',fold=g,rank=a.rank,condition=a.condition,
                            held=len(ix),low_generated_rate=lz[offset:end].mean(),hits_once=once.sum(),
                            hits_repeat=done.sum(),missed=(~t1[ix]).sum(),added_once=(once&~t1[ix]).sum(),
                            added_repeat=(done&~t1[ix]).sum(),added_110k=(once&~big_hits[ix]).sum(),
                            repeat_110k=(done&~big_hits[ix]).sum(),pool_condition=a.type1_pool,
                            actual_relation=sign[0],actual_extra=sign[1]))
        offset=end
    assert offset==9000
    rec=compare(lh[targets],t1[targets],additional[targets],recovered[targets])
    rec.update(dataset=n,fold=g,branch='B',low_control_rate=lc.mean(),low_generated_rate=lz.mean(),
               hits_repeat=repeated.sum(),repeat_110k=(repeated&~big_hits).sum(),
               added_110k=(recovered&~big_hits).sum(),missed_110k=(~big_hits[targets]).sum())
    bmetrics.plans=PLANS
    locked=bmetrics.run((n,g))[0]
    for a,b in zip(outputs,locked):
        assert a['condition']==b['condition'] and a['hits_repeat']==b['ours_repeat'] and a['hits_once']==b['ours_once']
    return rec,outputs,locked

def main():
    dest=RUN/'measurements'
    dest.mkdir(exist_ok=True)
    pending=[('A',c,pilot.directory(c)/'complete.csv') for c in A]
    pending+=[('B',(n,g),folder(n,g)/'B/done') for n,g in h.JOBS]
    buffers={k:[] for k in ['a_regions','a_conditions','a_seeds','b_regions','b_conditions','b_previous_metrics']}
    while pending:
        for side,case,flag in pending[:]:
            if not flag.exists():continue
            n,g,j=(case['dataset'],case['fold'],case['rank']) if side=='A' else (*case,0)
            cache=dest/f'{side}_{n}_{g}_{j}.pkl'
            if not cache.exists():
                data=a_run(case) if side=='A' else b_run(*case)
                pd.to_pickle(data,cache)
            results=pd.read_pickle(cache)
            for k,records in zip([k for k in buffers if k.startswith(side.lower())],results):
                buffers[k].extend(records if isinstance(records,list) else [records])
            print(side,n,g,j,results[0]['low_generated_rate'],flush=True)
            pending.remove((side,case,flag))
        if pending:
            if '--follow' not in sys.argv:raise RuntimeError('unfinished generation')
            time.sleep(4)
    for name,items in buffers.items():
        df=pd.DataFrame(items)
        df.sort_values([k for k in ['dataset','fold','rank','seed'] if k in df]).to_csv(R/f'{name}.csv',index=False)
if __name__=='__main__':main()
