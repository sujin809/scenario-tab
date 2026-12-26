"""Audit blind generators only after freezing all proposed cards and synthetic rows."""
from cards import *
from scipy.spatial import cKDTree
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss,average_precision_score

def project_cases(test,pool):
    # Whether any eligible card covers the exact observed condition in a hidden row.
    groups={}
    for item in pool:
        c=item['conditions']
        groups.setdefault(tuple(c),[]).append(tuple(c.values()))
    covered=np.zeros(len(test),bool)
    for ks,items in groups.items():
        covered |= pd.MultiIndex.from_frame(test[list(ks)]).isin(items)
    return covered

def tasks(name,train,test,generated,meta,reference_auc=None):
    target=meta['target']
    pos=sorted(train[target].unique())[-1]
    for task in ([target,'admin_per_page'] if name=='shoppers' else [target]):
        drop=[target]
        if name=='shoppers':drop.append('PageValues')
        if task=='admin_per_page':
            active=train.Administrative>0
            threshold=(train.Administrative_Duration[active]/train.Administrative[active]).median()
            drop.extend(['Administrative_Duration','BounceRates','ExitRates','ProductRelated_Duration','Informational_Duration'])
        else:threshold=None
        def split(z):
            if task=='admin_per_page':
                z=z[z.Administrative.gt(0)]
                y=z.Administrative_Duration/z.Administrative>threshold
            else:
                y=z[target].eq(pos)
            return z.drop(columns=drop),y.values
        a,ya=split(train)
        b,yb=split(test)
        disc=Discretizer(a,column_types(a))
        enc=OneHotEncoder(handle_unknown='ignore',dtype=np.float32)
        enc.fit(disc(a))
        tb=enc.transform(disc(b))
        raw=reference_auc
        arms={'raw':None,'resample':train.sample(1200,replace=True,random_state=seed),**generated}
        if reference_auc is not None:arms=generated
        for arm,extra in arms.items():
            extra_n=0
            if extra is not None:
                ext,yext=split(extra)
                extra_n=len(ext)
                x=pd.concat([a,ext],ignore_index=True)
                y=np.r_[ya,yext]
            else:x,y=a,ya
            m=ExtraTreesClassifier(n_estimators=64,min_samples_leaf=10,n_jobs=1,random_state=seed)
            m.fit(enc.transform(disc(x)),y)
            p=m.predict_proba(tb)[:,1]
            score=roc_auc_score(yb,p) if len(np.unique(yb))==2 else np.nan
            if raw is None:raw=score
            yield dict(task=task,threshold=threshold,arm=arm,train=len(a),added=extra_n,n=len(yb),
                       positive=int(yb.sum()),auc=score,delta_auc=score-raw,ap=average_precision_score(yb,p),
                       brier=brier_score_loss(yb,p))

def measure(name,root):
    meta,t=load(name)
    y=np.load(root/'group.npy')
    v=view(name,t.drop(columns=meta['target']))
    space=Space(v)
    z=space.encode(v)
    frozen=fit(z,K,seed)
    assert (y==frozen.labels_).all()
    scores=[];out=[];stats=[];detail=[]
    for g in range(K):
        folder=root/f'C{g+1}'
        if not (folder/'sampling.json').exists():
            raise FileNotFoundError(folder/'sampling.json')
        reg=json.loads((root/f'train_{g+1}.json').read_text())
        tr=t[y!=g].reset_index(drop=True)
        te=t[y==g].reset_index(drop=True)
        d=Training(name,tr,meta)
        pool=candidates(name,tr,d.uid)
        assert [r['conditions'] for r in shortlist(pool)]==[r['conditions'] for r in reg['t2']]
        q=z[y==g].astype(float)
        # Local 5th nearest other real neighbour (duplicates allowed). Fixed generation budget.
        r=cKDTree(q).query(q,k=6)[0][:,5]
        rng=np.random.default_rng(seed)
        sel=rng.choice(len(q),1200,replace=False)
        remain=np.setdiff1d(np.arange(len(q)),sel)
        ref_hit=(cKDTree(q[sel]).query(q[remain])[0]<=r[remain]+1e-8).mean()
        col=axes[name][0]
        nolevel=np.zeros(len(te),bool)
        for k in tr.select_dtypes('object'):
            if k!=meta['target']:nolevel|=~te[k].isin(tr[k]).values
        band=reg['t3']
        n3=int(te[col].between(*band[col]).sum()) if band else None
        stats.append(dict(group=g+1,train_n=len(tr),test_n=len(te),positive=te[meta['target']].eq(max(tr[meta['target']])).mean(),
              unseen_categorical=int(nolevel.sum()),axis=col,train_max=tr[col].max(),over_max=int((te[col]>tr[col].max()).sum()),
              in_T3=n3,n_T2=len(pool),any_T2=int(project_cases(te,pool).sum()),
              chosen_T2=int(project_cases(te,reg['t2']).sum()),real_ref=ref_hit))
        generated={}
        for kind in [1,2,3]:
            f=folder/f'T{kind}.csv'
            if not f.exists():
                assert kind==3 and band is None
                continue
            a=pd.read_csv(f,dtype={k:str for k in tr.select_dtypes('object')},float_precision='round_trip')
            ids=a.pop('uid')
            assert len(a)==1200 and not a.isna().any().any()
            for j in ids.unique():
                c={} if kind==1 else reg['t2'][int(j[-1])-1]['conditions'] if kind==2 else band
                assert d.valid(a[ids==j],kind,j,c).all()
            if kind==2:
                for ix,e in enumerate(reg['t2']):
                    c=e['conditions']
                    exact=int(te[list(c)].eq(pd.Series(c)).all(1).sum())
                    detail.append(dict(group=g+1,card=ix+1,rule=str(c),ab=e['pair_n'][0],ac=e['pair_n'][1],bc=e['pair_n'][2],
                                    train_exact=0,test_exact=exact,score=e['score']))
            generated['T'+str(kind)]=a
            h=space.encode(view(name,a.drop(columns=meta['target'])))
            hit=frozen.predict(h)==g
            dd=cKDTree(h[hit].astype(float)).query(q)[0] if hit.any() else np.full(len(q),np.inf)
            out.append(dict(group=g+1,kind=kind,n=len(a),unique=len(a.drop_duplicates()),hits=hit.sum(),hit=hit.mean(),
                            covered=int((dd<=r+1e-8).sum()),coverage=(dd<=r+1e-8).mean(),violations=0))
        for row in tasks(name,tr,te,generated,meta):scores.append(dict(group=g+1,**row))
        for file,records in [('geometry',out),('tasks',scores),('support',stats),('cards',detail)]:
            pd.DataFrame(records).to_csv(root/f'{file}.csv',index=False)
        print(name,g+1,stats[-1],flush=True)
if __name__=='__main__':
    measure(sys.argv[1],Path(sys.argv[2])/sys.argv[1])
