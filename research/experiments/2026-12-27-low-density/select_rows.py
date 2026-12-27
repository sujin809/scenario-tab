"""Use a fixed Type 1 density reference. Keep cell quotas and never change plotted positions."""
from candidates import *
from scipy.spatial import cKDTree
from generate_groups import constrained
from compile_rules import command
from sjds.common import violations
from tables import metadata,TARGET
from zipfile import ZipFile,ZIP_DEFLATED

arms={'extra':'Type 1 추가','uniform':'전체 제안 균등','absent':'학습 미관측 제안 균등','sparse':'학습 미관측 제안에서 저밀도 우선'}
def radius(base,q=None):
    ref=cKDTree(base)
    if q is None:return ref.query(base,k=[31])[0].ravel()
    return ref.query(q,k=[30])[0].ravel()

def run(n,g):
    path=LOW/n
    baseline=pd.read_pickle(path/'base.pkl')
    base=np.load(path/'base.npy')
    t=train(n,g)
    c,d=lexicon(n,t)
    tr=set(tuples(t[list(baseline)]))
    sp=Space(observed(n,baseline.iloc[:3000]))
    boundary=float(np.quantile(radius(base),.9))
    spec=plans(n,g)
    sets={};logs=[];alloc=[]
    for p in spec:
        j=p['rank']
        df=pd.read_pickle(path/f'candidate{j}.pkl')
        assert not copied(df,tr).any()
        xy=np.load(path/f'candidate{j}.npy')
        assert len(xy)==len(df)
        dist=radius(base,xy)
        features=sp.encode(observed(n,df))
        _,ids=np.unique(features,axis=0,return_inverse=True)
        sets[j]=(df,xy,dist,ids,code(df,d,p['relation']))
    saved={}
    for arm,arm_ko in arms.items():
        if arm=='extra':
            z=pd.read_pickle(path/'extra.pkl')
            loc=np.load(path/'extra.npy')
            rank=np.zeros(len(z),int)
        else:
            active=spec if arm=='uniform' else [p for p in spec if p['train_hits']==0]
            blocks=[];maps=[];tags=[]
            for i,p in enumerate(active):
                j=p['rank']
                size=10000//len(active)+int(i<10000%len(active))
                df,xy,dist,ids,bins=sets[j]
                rng=np.random.default_rng([81012,j,g])
                sample=constrained(df.assign(source_id=np.arange(len(df))),d,command(p),size,rng)
                sel=sample.source_id.to_numpy()
                quotas=np.bincount(bins[sel],minlength=4)
                if arm=='absent':saved[j]=quotas
                if arm=='sparse':
                    np.testing.assert_array_equal(saved[j],quotas)
                    chosen=[]
                    for k,q in enumerate(quotas):
                        if q==0:continue
                        members=rng.permutation(np.flatnonzero(bins==k))
                        _,first=np.unique(ids[members],return_index=True)
                        repeated=np.ones(len(members),int)
                        repeated[first]=0
                        # Sparse first, then distinct inputs, then the larger 30-NN radius.
                        order=np.lexsort((-dist[members],repeated,(dist[members]<boundary).astype(int)))
                        chosen.extend(members[order[:q]])
                    sel=np.array(chosen)
                    np.testing.assert_array_equal(np.bincount(bins[sel],minlength=4),saved[j])
                assert len(sel)==len(np.unique(sel))==size
                group=df.iloc[sel].reset_index(drop=True)
                assert (states(group,c,p['triple'])==7).all()
                blocks.append(group);maps.append(xy[sel]);tags.extend([j]*size)
                alloc.append(dict(dataset=n,fold=g,method=arm_ko,condition=p['scenario'],train_hits=p['train_hits'],
                        count=size,eligible=len(df),excluded=30000-len(df),sparse_available=int((dist>=boundary).sum()),
                        selected_sparse=int((dist[sel]>=boundary).sum()),**{f'cell{k}':m for k,m in enumerate(quotas)}))
            perm=np.random.default_rng(81013).permutation(10000)
            z=pd.concat(blocks,ignore_index=True).iloc[perm].reset_index(drop=True)
            loc=np.vstack(maps)[perm];rank=np.asarray(tags)[perm]
            assert not copied(z,tr).any()
            z.to_pickle(path/f'{arm}.pkl')
            np.save(path/f'{arm}.npy',loc)
        assert len(z)==len(loc)==10000 and list(z)==list(baseline)
        assert not violations(z,metadata(n)['rules']).any() and not z.isna().any().any()
        sparse=radius(base,loc)>=boundary
        if arm=='sparse':
            np.savez_compressed(path/'figure.npz',real=np.load(path/'real.npy'),type1=base,type2=loc,low=sparse)
            file=path/'SJDS_20000.csv'
            combined=pd.concat([baseline,z],ignore_index=True)
            combined.to_csv(file,encoding='utf-8-sig',index=False)
            back=pd.read_csv(file,dtype={k:str for k in z.select_dtypes('object')},
                             keep_default_na=False,float_precision='round_trip')
            pd.testing.assert_frame_equal(back,combined,check_exact=True)
            assert back.iloc[10000:].merge(t[list(baseline)],on=list(baseline),how='inner').empty
            gloss={p['rank']:p['scenario'] for p in spec}
            pd.DataFrame(dict(row=np.arange(1,20001),method=['Type 1']*10000+['Type 2']*10000,
                scenario=['']*10000+[gloss[j] for j in rank],low_density=np.r_[radius(base)>=boundary,sparse])).to_csv(
                    path/'legend.csv',encoding='utf-8-sig',index=False)
        logs.append(dict(dataset=n,fold=g,arm=arm,method=arm_ko,added=len(z),radius=boundary,
                         low_count=int(sparse.sum()),low_rate=sparse.mean(),train_exact=copied(z,tr).sum(),
                         distinct=len(z.drop_duplicates()),distinct_view=len(np.unique(sp.encode(observed(n,z)),axis=0))))
    return logs,alloc

if __name__=='__main__':
    logs=[];alloc=[]
    for n,g in jobs():
        a,b=run(n,g)
        logs.extend(a);alloc.extend(b)
    pd.DataFrame(logs).to_csv(RES/'selection.csv',index=False)
    pd.DataFrame(alloc).to_csv(RES/'allocation.csv',index=False)
    with ZipFile(LOW/'SJDS_20000_per_table.zip','w',ZIP_DEFLATED) as archive:
        for n,g in jobs():
            for file in ['SJDS_20000.csv','legend.csv']:archive.write(LOW/n/file,n+'/'+file)
        archive.writestr('README.txt',('세 데이터셋마다 첫 10,000행은 Type 1, 다음 10,000행은 Type 2입니다. '
            'legend.csv의 row는 헤더를 제외한 행 순번입니다. low_density는 해당 분할의 고정된 Type 1 지도에서 30번째 이웃 거리가 상위 10% 경계 이상인지를 나타냅니다. '
            'Type 2는 학습표와 생성 스키마 전 열이 일치하는 후보를 제외했습니다. 내부 중복과 가린 실측과의 일치는 허용합니다. 개인정보 보호를 보장하지 않습니다.').encode())
    print(pd.DataFrame(logs).round(4).to_string(index=False))
