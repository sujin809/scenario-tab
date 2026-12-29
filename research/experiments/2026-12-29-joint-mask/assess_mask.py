"""Evaluation after the draws are frozen. Original-feature and 2D reach are separate."""
import sys,time
from importlib.util import module_from_spec,spec_from_file_location
from unittest.mock import patch
from scipy.spatial import cKDTree
from sklearn.neighbors import NearestNeighbors
from split_data import HERE,ROOT,SOURCE,FOLDS,pd,np,raw
from common_split import view
from tables import Space
from discover import h, catalog
from verification import flags,keyed


def load_region_module(name):
    spec=spec_from_file_location('joint_'+name,SOURCE/(name+'.py'))
    module=module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Other experiments also define regions.py. Keep the frozen definitions local.
with patch.dict(sys.modules,regions=load_region_module('regions')):
    rules=load_region_module('profile_groups').rules


def get_hits(name,t,mask):
    # Exactly the earlier radius and 8/15 rule, evaluated with the new labels.
    space=Space(view(name,t))
    def encode(z):
        return space.encode(view(name,z)).astype(float)
    full=encode(t)
    x=full[mask]
    radii=cKDTree(x).query(x,k=[6])[0][:,0]+1e-8
    tree=(NearestNeighbors(n_neighbors=15,algorithm='brute',n_jobs=1).fit(full)
          if name=='Adult' else cKDTree(full))
    def evaluate(df,selected):
        vectors=encode(df)
        close=cKDTree(vectors).query_ball_point(x,radii)
        eligible=np.zeros(len(vectors),bool)
        loc=np.unique(np.concatenate(close).astype(int))
        if len(loc):
            vals,rev=np.unique(vectors[loc],axis=0,return_inverse=True)
            k=(tree.kneighbors(vals,return_distance=False) if name=='Adult'
               else tree.query(vals,k=15)[1])
            eligible[loc]=(mask[k].sum(axis=1)>=8)[rev]
        matched=[np.array(ids,dtype=int)[eligible[ids]] for ids in close]
        all_hits=np.array([len(ids)>0 for ids in matched])
        common=np.array([selected[ids].any() for ids in matched])
        return all_hits,common,matched
    return evaluate


def evaluate(n,g):
    out=ROOT/f'{n}_{g}'
    if (out/'scores.csv').exists():return
    split=np.load(ROOT/f'{n}_split.npz')
    idx=np.load(out/'indices.npz')
    t=raw(n)
    mask=split['labels']==g
    np.testing.assert_array_equal(idx['test'],np.flatnonzero(mask))
    test=t.loc[mask].reset_index(drop=True)
    train=pd.read_pickle(out/'train.pkl')
    pd.testing.assert_frame_equal(train,t.iloc[idx['train']].reset_index(drop=True))
    observed=split['real'][mask]
    radius=cKDTree(observed).query(observed,k=[6])[0][:,0]+1e-8
    feature,trait=rules(n,test)[1][g]
    test_trait=trait.to_numpy(bool)
    hit=get_hits(n,t,mask)
    rec=dict(dataset=n,fold=g,trait=feature,held=len(test),actual_trait=test_trait.sum(),
             remaining_trait=rules(n,train)[1][g][1].sum())
    detail={}
    for arm in ('one','two'):
        z=pd.read_pickle(out/f'{arm}.pkl')
        uv=np.load(out/f'{arm}_xy.npy')
        assert len(z)==len(uv)==30000 and np.isfinite(uv).all()
        inside=np.argmin(((uv[:,None]-split['centers'])**2).sum(axis=2),axis=1)==g
        # Require each 2D match to fall within the missing region, not across a border.
        near=(cKDTree(uv[inside]).query(observed)[0]<=radius)
        selected=rules(n,z)[1][g][1].to_numpy(bool)
        covered,common,matched=hit(z,selected)
        detail[arm]=covered
        detail[arm+'_map']=near
        detail[arm+'_trait']=common & test_trait
        for name,x in [('inside',inside),('near',near),('hit',covered),
                       ('trait',selected),('inside_trait',selected&inside),
                       ('same_trait',detail[arm+'_trait']),('map_and_hit',near&covered)]:
            rec[arm+'_'+name]=int(x.sum())
        rec[arm+'_unique']=len(z.drop_duplicates())
    # The final arm is Type 2. Keep its row indices for condition-specific matches.
    rec.update(both=(detail['two']&detail['one']).sum(),
               only=(detail['two']&~detail['one']).sum(),
               both_missed=(~detail['two']&~detail['one']).sum(),
               only_same_trait=(detail['two_trait']&~detail['one']).sum(),
               only_map=(detail['two_map']&~detail['one_map']).sum(),
               copies=int(flags(z,keyed(train[list(z)])).sum()))
    detail['only']=detail['two']&~detail['one']
    assert rec['copies']==0
    # Directly check the exact proposed conditions and the same scenario's own draws.
    c,_=catalog(n,h.clean(n,train))
    plans=pd.read_csv(out/'plans.csv')
    pos=0
    condition=np.zeros(len(test),bool)
    direct=condition.copy()
    examples=[]
    for p in plans.itertuples():
        stop=pos+p.generated
        assert (h.states(z.iloc[pos:stop],c,p.triple)==7).all()
        assert not (h.states(train,c,p.triple)==7).any()
        same=h.states(test,c,p.triple)==7
        ok=same.copy()
        for i in np.flatnonzero(same):
            ok[i]=np.any((matched[i]>=pos)&(matched[i]<stop))
        condition|=same
        direct|=ok
        examples.append(dict(dataset=n,fold=g,condition=p.condition,generated=p.generated,
                             hidden_matches=same.sum(),direct=ok.sum(),only=(ok&~detail['one']).sum()))
        pos=stop
    assert pos==len(z)
    rec.update(scenarios=len(plans),conditions_found=sum(p['hidden_matches']>0 for p in examples),
               matched=condition.sum(),direct=direct.sum(),direct_only=(direct&~detail['one']).sum())
    print(n,g,'map',rec['two_near'],'feature',rec['two_hit'],'only',rec['only'],'of',len(test),flush=True)
    np.savez_compressed(out/'reached.npz',**detail)
    pd.DataFrame(examples).to_csv(out/'match.csv',index=False)
    pd.DataFrame([rec]).to_csv(out/'scores.csv',index=False)


if __name__=='__main__':
    tasks=FOLDS.copy()
    deadline=time.monotonic()+3600
    while tasks:
        for n,g in tasks.copy():
            out=ROOT/f'{n}_{g}'
            if all((out/f'{arm}_xy.npy').exists() for arm in ['one','two']):
                evaluate(n,g)
                tasks.remove((n,g))
                break
        else:
            if time.monotonic()>deadline:raise RuntimeError(tasks)
            time.sleep(2)
    for stem in ('match','scores'):
        df=pd.concat([pd.read_csv(ROOT/f'{n}_{g}'/(stem+'.csv')) for n,g in FOLDS],ignore_index=True)
        df=df.sort_values(['dataset','fold'],kind='stable')
        df.to_csv(HERE/'results'/(stem+'.csv'),index=False)
    df.drop(columns=['fold','trait','remaining_trait']).groupby('dataset').sum().to_csv(HERE/'results/summary.csv')
