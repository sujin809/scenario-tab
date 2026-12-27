"""Keep the original seed, scenario and row position. Only exclude exact training rows."""
from collections import Counter
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json, os
import numpy as np
import pandas as pd
from hypotheses_first import JOBS, N, SEEDS, OUT, SRC, TARGET, train, lexicon, code, states, packet
from sjds.common import violations
from tables import metadata

HERE=Path(__file__).resolve().parent
RESULT=HERE/'results'
DEST=Path(os.environ['MAIN_OUT'])
assert DEST.is_absolute() and not DEST.is_relative_to(HERE.parents[2])

def tuples(df):
    return df.itertuples(index=False,name=None)

def copied(df,train_rows):
    return np.fromiter((x in train_rows for x in tuples(df)),bool,count=len(df))

def replace(part,pool,train_rows,relation,d,seed):
    bad=copied(part,train_rows)
    if not bad.any():return part,bad
    # Exclude already drawn candidate occurrences, not all rows with that value.
    used=Counter(tuples(part))
    unused=[]
    for i,k in enumerate(tuples(pool)):
        if used[k]:
            used[k]-=1
        elif k not in train_rows:
            unused.append(i)
    assert not any(used.values())
    rng=np.random.default_rng(seed)
    remaining=pool.iloc[rng.permutation(unused)].reset_index(drop=True)
    source=code(part,d,relation)
    target=code(remaining,d,relation)
    clean=part.copy()
    for cell in np.unique(source[bad]):
        ids=np.flatnonzero(bad & (source==cell))
        donors=np.flatnonzero(target==cell)[:len(ids)]
        assert len(donors)==len(ids)
        for k in part:
            clean.loc[ids,k]=remaining[k].to_numpy()[donors]
    np.testing.assert_array_equal(code(clean,d,relation),source)
    assert not copied(clean,train_rows).any()
    return clean,bad

def process(n,g):
    folder=OUT/n/f'fold{g}'
    dst=DEST/n/f'fold{g}'
    dst.mkdir(parents=True,exist_ok=True)
    t=train(n,g).drop(columns=['PageValues'],errors='ignore')
    c,d=lexicon(n,train(n,g))
    train_rows=set(tuples(t))
    cols=list(t)
    plans=[a for a in json.loads(packet(n,g,'rules').read_text()) if a['allocation']]
    for a in plans:assert (states(t,c,a['triple'])==7).sum()==a['train_hits']
    audit=[]
    for s in SEEDS:
        raw=pd.read_pickle(folder/f'{s}_1.pkl')
        assert list(raw)==cols and not raw.isna().any().any()
        parts=[]; ranks=[]; unseen=[]
        for a in plans:
            j=a['rank']
            part=pd.read_pickle(folder/f'{s}_part{j}.pkl')
            pool=pd.read_pickle(folder/f'{s}_pool{j}.pkl')
            assert list(part)==list(pool)==cols
            clean,mask=replace(part,pool,train_rows,a['relation'],d,[1227,g,j,s])
            assert len(clean)==a['allocation'] and (states(clean,c,a['triple'])==7).all()
            parts.append(clean)
            ranks.extend([j]*len(clean))
            unseen.extend([a['train_hits']==0]*len(clean))
        order=pd.Series(range(N)).sample(frac=1,random_state=s+111).to_numpy()
        fixed=pd.concat(parts,ignore_index=True).iloc[order].reset_index(drop=True)
        changed=copied(raw,train_rows)
        assert len(fixed)==N and len(t)>0 and not fixed.isna().any().any()
        pd.testing.assert_frame_equal(raw[~changed],fixed[~changed],check_exact=True)
        assert not violations(fixed,metadata(n)['rules']).any()
        fixed.to_pickle(dst/f'{s}_1.pkl')
        if s==101:
            np.savez(dst/'membership.npz',unseen=np.array(unseen)[order],
                     rank=np.array(ranks)[order],changed=changed)
        name=f'{n}/split_{g+1}_seed_{s}.csv'
        path=DEST/'tables'/name
        path.parent.mkdir(exist_ok=True,parents=True)
        fixed.to_csv(path,index=False,encoding='utf-8-sig')
        check=pd.read_csv(path,dtype={k:str for k in t.select_dtypes('object')},
                          keep_default_na=False,float_precision='round_trip')
        pd.testing.assert_frame_equal(fixed,check,check_exact=True)
        assert not copied(check,train_rows).any()
        assert check.merge(t,on=cols,how='inner').empty
        audit.append(dict(dataset=n,fold=g,seed=s,training=len(t),columns=len(cols),
                          type2=len(check),replaced=changed.sum(),train_exact=0,
                          unseen_conditions=sum(unseen),observed_conditions=N-sum(unseen),file=name))
    print(n,g,[a['replaced'] for a in audit],flush=True)
    return audit

if __name__=='__main__':
    counts=pd.DataFrame([v for n,g in JOBS for v in process(n,g)])
    # Attach human-readable evaluation labels after all selection has completed.
    before=HERE.parent/'2026-12-27-verified/results'
    names=pd.read_csv(before/'splits.csv')[['dataset','fold','group']]
    counts=counts.merge(names,on=['dataset','fold'],validate='many_to_one')
    old=pd.read_csv(before/'duplicates.csv')
    check=counts.merge(old,on=['dataset','fold','seed'],validate='one_to_one')
    assert len(check)==45 and (check.replaced==check.train_match).all()
    counts.to_csv(RESULT/'audit.csv',index=False)
    with ZipFile(DEST/'Type2_train_filtered.zip','w',ZIP_DEFLATED) as f:
        for name in counts.file:f.write(DEST/'tables'/name,name)
        f.writestr('manifest.csv',counts.to_csv(index=False).encode('utf-8-sig'))
        f.writestr('README.txt',('각 파일은 별도의 분할·시드에서 생성한 3,000행이다. manifest.csv의 group은 해당 분할에서 가린 집단이다. '
             '각 학습표와 생성 스키마 전 열이 같은 경우만 같은 제안의 후보에서 교체했다. 가린 실측과의 일치 및 표 안팎의 반복은 허용한다. '
             'Shoppers는 PageValues를 제외했다. 이전 성능표는 교체 전 표본으로 계산했다.').encode())
