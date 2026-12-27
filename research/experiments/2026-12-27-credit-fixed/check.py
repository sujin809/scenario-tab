from geometry import *
def check():
    t,space,z,k,y=load_real()
    geo=pd.read_csv('audit/geometry.csv');runs=pd.read_csv('audit/task.csv')
    assert len(geo)==30 and len(runs)==80
    primary=int(np.random.default_rng(1227).integers(5))
    raw=t.drop(columns='default')
    rows=[]
    for g in range(5):
        tr=t[y!=g];test=t[y==g]
        assert len(tr)+len(test)==30000
        assert len(test)==len(pd.read_pickle(f'hidden/{g}.pkl'))
        for seed in cfg['seeds']:
            for i,a in enumerate(load_synthetic(g,seed,t),1):
                assert a.columns.equals(t.columns) and len(a)==10000 and a.notna().all().all()
                assert not any(col in a.columns for col in ['group','cluster','index','id','ID'])
                x=embed(space,a)
                lab=k.predict(x)
                counts=np.bincount(lab,minlength=5)
                row=geo[(geo.group==g)&(geo.arm==f'type{i}')&(geo.seed==seed)].iloc[0]
                assert counts[g]==row.inside
                ident=pd.util.hash_pandas_object(a,index=False)
                same_train=ident.isin(pd.util.hash_pandas_object(tr,index=False)).sum()
                same_test=ident.isin(pd.util.hash_pandas_object(test,index=False)).sum()
                for j,n in enumerate(counts):rows.append(dict(group=g,seed=seed,arm=f'type{i}',assigned=j,count=n,
                    exact_train=same_train,exact_test=same_test))
        probs=np.load(f'hidden/probs{g}.npz')
        assert np.array_equal(probs['truth'],test.default.eq('yes').to_numpy())
        for arm in ['real','resample','type1','type2']:
            p=probs[arm]
            rec=runs[(runs.group==g)&(runs.seed==0)&(runs.arm==arm)].iloc[0]
            assert int(probs['truth'][np.argsort(-p,kind='stable')[:len(p)//10]].sum())==rec.found
    out=pd.DataFrame(rows)
    out.to_csv('audit/assignment.csv',index=False)
    print(out.query('group==@primary').groupby(['arm','assigned'])['count'].mean())
    print(out.query('group==@primary').drop_duplicates(['seed','arm'])[['seed','arm','exact_train','exact_test']])
    print('All 30 batches and 20 ensembles match.')
if __name__=='__main__':check()
