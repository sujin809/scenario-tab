from recovery import *
from sklearn.metrics import adjusted_rand_score,silhouette_score

RES=STUDY/'results'

def gather(stem):
    frame=pd.concat([pd.read_csv(OUT/n/f'fold{g}/{stem}.csv') for n in NAMES for g in range(5)],ignore_index=True)
    frame.to_csv(RES/f'{stem}.csv',index=False)
    return frame

def summary():
    ref=pd.read_csv(ROOT/'sjds_dag/results/benchmark.csv')
    ref.loc[ref.method!='Adaptive DAG','source']='archive'
    run=pd.concat([pd.read_csv(OUT/n/'benchmark.csv') for n in NAMES])
    for n in NAMES:
        cols=['pair','c2st','auc','f1','copy']
        np.testing.assert_allclose(run.loc[run.dataset==n,cols],ref.loc[(ref.dataset==n)&(ref.method=='Adaptive DAG'),cols],atol=1e-9)
    pd.concat([ref[ref.method!='Adaptive DAG'],run]).sort_values('dataset',kind='stable').to_csv(RES/'benchmark.csv',index=False)
    cases=gather('recovery')
    assert len(cases)==270
    keys=['dataset','fold','group','training','held','rank','scenario','arm','forecast','forecast_correct']
    stats=cases.groupby(keys,sort=False).mean(numeric_only=True).drop(columns='seed').reset_index()
    stats.to_csv(RES/'means.csv',index=False)
    tests=gather('test')
    ids=np.argsort(tests.p.values)
    tests.loc[ids,'holm']=np.minimum(1,np.maximum.accumulate(tests.p.values[ids]*np.arange(len(tests),0,-1)))
    tests.to_csv(RES/'test.csv',index=False)
    rows=[];splits=[];stable=[]
    for name in NAMES:
        t=raw(name)
        labels=np.load(OUT/name/'labels1227.npy')
        assert len(labels)==len(t) and len(np.unique(labels))==5
        assert (sum((labels==j).astype(int) for j in range(5))==1).all()
        v=observed(name,t)
        assert pd.DataFrame({'key':pd.util.hash_pandas_object(v,index=False),'fold':labels}).groupby('key').fold.nunique().max()==1
        u=np.load(OUT/name/'layout.npy')
        z=Space(v).encode(v)
        assert np.isfinite(np.load(OUT/name/'synthetic_map.npy')).all()
        stable.append(dict(dataset=name,ari=adjusted_rand_score(labels,np.load(OUT/name/'labels303.npy')),
                           silhouette_umap=silhouette_score(u,labels,sample_size=2500,random_state=1227),
                           silhouette_raw=silhouette_score(z,labels,sample_size=2500,random_state=1227)))
        for g in range(5):
            tr,plans=getplans(name,g)
            assert tr.equals(t[labels!=g].reset_index(drop=True))
            assert pd.read_pickle(OUT/name/f'hidden{g}.pkl').equals(t[labels==g].reset_index(drop=True))
            assert not np.intersect1d(np.where(labels==g)[0],np.where(labels!=g)[0]).size
            group=LABELS[name][g]
            h=t[labels==g]
            if name=='Adult':
                description=f"미혼 {h['marital-status'].eq('Never-married').mean():.1%} · 기혼 동거 {h['marital-status'].eq('Married-civ-spouse').mean():.1%} · 민간 고용 {h.workclass.eq('Private').mean():.1%} · 직종 미기재 {h.occupation.eq('?').mean():.1%}"
            if name=='Credit':
                a=observed(name,h)
                s=a.filter(like='state').values
                description=f"연체 {(s>0).mean():.1%} · 이월 {(s==0).mean():.1%} · 미사용·전액 납부 {(s<0).mean():.1%} · 사용률 중앙값 {np.median(a.filter(like='balance').values):.1%}"
            if name=='Shoppers':
                description=f"재방문 {h.VisitorType.eq('Returning_Visitor').mean():.1%} · 정보 페이지 방문 {h.Informational.gt(0).mean():.1%} · 상품 페이지 수 중앙값 {h.ProductRelated.median():.0f} · 이탈률 중앙값 {h.BounceRates.median():.2%}"
            splits.append(dict(dataset=name,fold=g,group=group,training=len(tr),held=len(h),description=description))
            for i,p in enumerate(plans,1):
                pair=p['pair'].split('+')
                c=catalog(name,tr)
                a,b=flags(name,tr,c,pair)
                rows.append(dict(dataset=name,fold=g,group=group,rank=i,scenario=describe(name,c,pair),**p,
                  support=int((a&b).any(1).sum()),opportunities=int(a.sum()),joint=int((a&b).sum()),
                  training_given=float(b[a].mean()),training_without=float(b[~a].mean())))
    pd.DataFrame(rows).to_csv(RES/'scenarios.csv',index=False)
    pd.DataFrame(splits).to_csv(RES/'splits.csv',index=False)
    pd.DataFrame(stable).to_csv(RES/'stability.csv',index=False)
    gen=gather('gen')
    assert len(gen)==180 and gen.generated.sum()==540000
    print(stats.query('rank==1').groupby(['dataset','arm'])[['coverage','precision','focused','pair_tvd','unique','distance','real_distance','event','conditional_tvd','common','forecast_correct']].mean().round(4).to_string())
    print(tests[tests.holm<.05].groupby(['dataset','rank']).size())
    wide=stats.pivot(index=['dataset','group','rank','scenario'],columns='arm',values='coverage').reset_index()
    print(wide.sort_values('Type 2',ascending=False).groupby(['dataset','group']).head(1).round(3).to_string(index=False))

if __name__=='__main__':
    if sys.argv[1:]==['utility']:
        data=gather('utility')
        assert len(data)==180 and len(gather('utility_seeds'))==540
        print(data.groupby(['scope','dataset','arm'])[['hits','auc','average_precision']].mean().round(4).to_string())
    else: summary()
