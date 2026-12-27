"""After evaluation only. Do not train or score with these output tables."""
from hypotheses_first import *
from collisions import flags,keyed,schema
from recovery import LABELS
from tables import metadata
from sjds.common import violations
from zipfile import ZipFile,ZIP_DEFLATED

def export(n,g):
    folder=OUT/n/f'fold{g}'
    assert (folder/'scores.csv').exists() and (folder/'utility.csv').exists()
    t=train(n,g)
    c,d=lexicon(n,t)
    real=schema(n)
    pred=[k for k in real if k!=TARGET[n]]
    avoid=keyed(real[pred])
    hist=pd.read_csv(folder/'gen.csv')
    active=hist[hist.allocation>0]
    assert len(active)>0
    logs=[]
    for seed in SEEDS:
        used=set()
        parts=[]
        for a in active.itertuples():
            j=a.rank
            z=pd.read_pickle(folder/f'{seed}_part{j}.pkl')
            def unique(data):
                good=~flags(data[pred],avoid)&~flags(data[pred],used)
                return data[good].drop_duplicates(subset=pred).reset_index(drop=True)
            kept=unique(z)
            orig=len(kept)
            used.update(keyed(kept[pred]))
            if len(kept)<len(z):
                sources=[folder/f'{s}_pool{j}.pkl' for s in SEEDS]
                other=unique(pd.concat([pd.read_pickle(v) for v in sources],ignore_index=True))
                donor=other.sample(n=min(len(other),len(z)-orig),random_state=seed)
                used.update(keyed(donor[pred]))
                kept=pd.concat([kept,donor],ignore_index=True)
            assert len(kept)==len(z) and (states(kept,c,a.triple)==7).all(),(n,g,j,orig,len(kept))
            parts.append(kept)
        syn=pd.concat(parts,ignore_index=True).sample(frac=1,random_state=seed).reset_index(drop=True)
        file=OUT/'delivery'/n/(LABELS[n][g]+f' 제외_시드 {seed}.csv')
        file.parent.mkdir(exist_ok=True,parents=True)
        syn.to_csv(file,index=False,encoding='utf-8-sig')
        check=pd.read_csv(file,dtype={k:str for k in real.select_dtypes('object')},float_precision='round_trip',keep_default_na=False)
        pd.testing.assert_frame_equal(check,syn,check_exact=True)
        assert len(check)==N and not check.duplicated(pred).any() and not violations(check,metadata(n)['rules']).any()
        assert check.merge(real,on=pred,how='inner').empty
        orig=pd.read_pickle(folder/f'{seed}_1.pkl')
        logs.append(dict(dataset=n,fold=g,group=LABELS[n][g],seed=seed,rows=N,
            replaced=N-len(keyed(orig[pred])-avoid),full_match=0,input_match=0,within_file_repeat=0,
            file=file.relative_to(OUT/'delivery').as_posix()))
    return logs

if __name__=='__main__':
    report=pd.DataFrame([r for n,g in JOBS for r in export(n,g)])
    report.to_csv(RES/'delivery.csv',index=False)
    with ZipFile(OUT/'SJDS_verified_tables.zip','w',ZIP_DEFLATED) as z:
        for name in report.file:z.write(OUT/'delivery'/name,name)
        z.writestr('파일별 구성.csv',report.to_csv(index=False).encode('utf-8-sig'))
        z.writestr('사용 안내.txt','각 파일은 한 분할, 한 시드에 해당하는 별도의 3천 행입니다. 가린 실측까지 포함한 전체 원본과 입력이 같거나 한 파일 안에서 반복된 행은 같은 명세의 후보에서 보충했습니다. 점수 계산에는 원래 평가 표를 사용했습니다. 파일 사이에는 중복이 가능하며 독립 검증이나 개인정보 보호를 보장하지 않습니다. 학습에서 이미 관측된 조건도 포함한 Type 2 생성 시도입니다.'.encode())
    print(report.groupby('dataset').replaced.sum())
