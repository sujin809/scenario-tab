"""Translate open, structured hypotheses to locally supported conditional DAG sampling."""
from open_plans import *
from conditional import Cohort
from generate_groups import constrained,spec
from multiprocessing import get_context
import shutil, re

def assess(n,g,t,p,c,d,ref,rank):
    keys=[p[k] for k in 'abc']
    key='+'.join(keys)
    columns={c[k][1] for k in keys}
    h=np.bincount(states(t,c,key),minlength=8)
    refs=np.flatnonzero(states(ref,c,key)==7)
    x,y,z=[p[k] for k in 'xyz']
    xy={d[x][1],d[y][1]}
    pair=x+'/'+y
    local=t.loc[np.isin(states(t,c,key),[6,5,3])]
    global_d=delta(cells(code(t,d,pair)))
    H=cells(code(local,d,pair))
    local_d=delta(H)
    m=H.sum(1).min()
    rel=''
    if len(xy)<2 or xy&columns:rel='조건 열과 중복 또는 동일 열'
    elif n=='Credit' and ('_' not in y or ('_' in x and int(x[-1])>=int(y[-1]))):rel='시간 순서 부적합'
    elif m<10 or H.sum(0).min()<5:rel='관계 추정 표본 부족'
    valid_z=d[z][1] not in columns | xy
    omit=''
    if len(columns)!=3:omit='조건 열 중복'
    elif h[[6,5,3]].min()<10:omit='두 조건만 충족하는 일부 집단 10명 미만'
    elif len(refs)==0:omit='동일 조건 Type 1 표본 없음'
    rec=dict(dataset=n,fold=g,rank=rank,scenario=' · '.join(c[k][0] for k in keys),triple=key,
        train_n=len(t),train_hits=h[7],reference_hits=len(refs),ab=h[6],ac=h[5],bc=h[3],
        omit=omit,x_label=d[x][0],y_label=d[y][0],z_label=d[z][0],skip_change=rel,
        valid_check=valid_z,base=global_d,local=local_d,**p)
    rule=dict(model_pair=pair,model_change=p['direction'],relations={pair:[global_d*100,local_d*100,m]})
    rec['target']=spec(rule) if not rel else np.nan
    # Count only explicit claims with a unit of people or records. A value appearing elsewhere
    # in the packet is necessary but insufficient evidence that its associated description is right.
    listed=profile(n,t)
    pool={len(t)}|{k for tab in ['attributes','behaviors'] for a in listed[tab] for k in [a[3],*a[4]]}
    cited=[int(u.replace(',','')) for u in re.findall(r'(?<![\d.])(\d[\d,]*)\s*(?:명|건)',p['evidence_ko'])]
    rec.update(cited=len(cited),not_in_counts=sum(v not in pool for v in cited))
    return rec,rule,refs

def run(job):
    n,g=job
    folder=OUT/n/f'fold{g}'
    folder.mkdir(parents=True,exist_ok=True)
    t=train(n,g)
    ref=pd.read_pickle(SRC/n/f'fold{g}/reference.pkl')
    assert len(ref)==90000
    for seed in SEEDS:shutil.copyfile(SRC/n/f'fold{g}/{seed}_0.pkl',folder/f'{seed}_0.pkl')
    c,d=lexicon(n,t)
    desc=[assess(n,g,t,p,c,d,ref,j) for j,p in enumerate(plans(n,g),1)]
    gen=Cohort(n,t)
    gen.cat=c
    accepted=[]
    for a,rule,refs in desc:
        j=a['rank']
        print(n,g,j,a['scenario'],a['train_hits'],a['reference_hits'],a['omit'],a['skip_change'],flush=True)
        if a['omit']:continue
        gen.fit(a['triple'])
        for seed in SEEDS:
            z,counts=gen.sample(seed,j)
            z.to_pickle(folder/f'{seed}_pool{j}.pkl')
        ref.iloc[refs].reset_index(drop=True).to_pickle(folder/f'matches{j}.pkl')
        accepted.append(j)
    for a,rule,refs in desc:a['allocation']=N//len(accepted) if a['rank'] in accepted else 0
    logs=[]
    for seed in SEEDS:
        rng=np.random.default_rng([seed,4303])
        syn=[];ctrl=[]
        for a,rule,refs in desc:
            j=a['rank']
            count=a['allocation']
            if not count:continue
            z=pd.read_pickle(folder/f'{seed}_pool{j}.pkl')
            pair=rule['model_pair']
            before=delta(cells(code(z,d,pair)))
            s=(constrained(z,d,rule,count,rng) if not a['skip_change'] else z.iloc[rng.permutation(len(z))[:count]]).reset_index(drop=True)
            after=delta(cells(code(s,d,pair)))
            r=ref.iloc[rng.choice(refs,size=count,replace=True)].reset_index(drop=True)
            logs.append(dict(dataset=n,fold=g,seed=seed,rank=j,before=before,after=after,target=a['target'],n=count))
            for tag,bucket,f in [('part',syn,s),('control',ctrl,r)]:
                assert (states(f,c,a['triple'])==7).all()
                bucket.append(f)
                f.to_pickle(folder/f'{seed}_{tag}{j}.pkl')
        for suffix,parts in [('1',syn),('match1',ctrl)]:
            frame=pd.concat(parts,ignore_index=True).sample(frac=1,random_state=seed+111).reset_index(drop=True) if parts else pd.read_pickle(folder/f'{seed}_0.pkl')
            assert len(frame)==N
            frame.to_pickle(folder/f'{seed}_{suffix}.pkl')
    pd.DataFrame(logs).to_csv(folder/'changes.csv',index=False)
    pd.DataFrame([a for a,_,_ in desc]).to_csv(folder/'gen.csv',index=False)
if __name__=='__main__':
    with get_context('fork').Pool(3) as p:list(p.imap_unordered(run,JOBS))
