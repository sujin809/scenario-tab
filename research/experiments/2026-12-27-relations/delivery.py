"""Export private, input-disjoint copies after the experimental tables are locked."""
from proposal import *
from tables import SEEDS,N,metadata
from collisions import flags,keyed,schema
from sjds.common import violations
from recovery import LABELS,waitgen
from conditional import Cohort
from generate_groups import constrained
from zipfile import ZipFile,ZIP_DEFLATED
def run(n,g):
    folder=waitgen(OUT/n,g)
    plans=proposals(n,g)
    t=load(n,g)
    d=levels(n,t)
    cat=library(n,t)
    real=schema(n)
    pred=[k for k in real if k!=TARGET[n]]
    avoid=keyed(real[pred])
    log=[]
    gen=None
    cache={}
    for seed in SEEDS:
        used=set()
        result=[]
        rng=np.random.default_rng(seed+178)
        for j,a in enumerate(plans,1):
            p=a['triple']
            z=pd.read_pickle(folder/f'{seed}_part{j}.pkl')
            def unique(data):
                good=~flags(data[pred],avoid)&~flags(data[pred],used)
                return data[good].drop_duplicates(subset=pred).reset_index(drop=True)
            kept=unique(z)
            orig=len(kept)
            used.update(keyed(kept[pred]))
            # Preserve each component's assigned size. Reuse independent same-plan draws first.
            if len(kept)<len(z):
                other=unique(pd.concat([pd.read_pickle(folder/f'{s}_part{j}.pkl') for s in SEEDS if s!=seed],ignore_index=True))
                donor=other.sample(n=min(len(other),len(z)-len(kept)),random_state=seed)
                used.update(keyed(donor[pred]))
                kept=pd.concat([kept,donor],ignore_index=True)
            rep=len(kept)-orig
            b=0
            while len(kept)<len(z):
                if gen is None:gen=Cohort(n,t)
                if getattr(gen,'key',None)!=p:gen.fit(p)
                b+=1
                assert b<=30
                bank,_=gen.sample(seed+100000*b,j)
                valid=unique(bank)
                if not len(valid):continue
                donor=constrained(valid,d,a,min(len(valid),len(z)-len(kept)),rng)
                used.update(keyed(donor[pred]))
                kept=pd.concat([kept,donor],ignore_index=True)
            assert len(kept)==len(z) and (states(kept,cat,p)==7).all()
            result.append(kept)
            log.append(dict(dataset=n,fold=g,group=LABELS[n][g],seed=seed,rank=j,scenario=' · '.join(a['events']),rows=len(z),
               retained=orig,from_other_seeds=rep,extra_draws=len(kept)-orig-rep))
        merged=pd.concat(result,ignore_index=True).sample(frac=1,random_state=seed).reset_index(drop=True)
        target=OUT/'delivery'/n/(LABELS[n][g]+f' 제외_시드 {seed}.csv')
        target.parent.mkdir(exist_ok=True,parents=True)
        merged.to_csv(target,index=False,encoding='utf-8-sig')
        check=pd.read_csv(target,dtype={k:str for k in real.select_dtypes('object')},float_precision='round_trip',keep_default_na=False)
        pd.testing.assert_frame_equal(check,merged,check_exact=True)
        assert len(check)==N and not check.duplicated(pred).any() and not violations(check,metadata(n)['rules']).any()
        assert check.merge(real,on=pred,how='inner').empty
        for row in log[-3:]:row.update(file=target.relative_to(OUT/'delivery').as_posix(),full_match=0,input_match=0,within_file_repeat=0)
    print(n,g,sum(r['extra_draws'] for r in log),flush=True)
    return log
if __name__=='__main__':
    records=[r for n in ['Shoppers','Adult','Credit'] for g in range(5) for r in run(n,g)]
    t=pd.DataFrame(records)
    t.to_csv(RES/'delivery.csv',index=False)
    with ZipFile(OUT/'SJDS_relation_tables.zip','w',ZIP_DEFLATED) as z:
        for name in t.file.unique():z.write(OUT/'delivery'/name,name)
        z.writestr('파일별 구성.csv',t.to_csv(index=False).encode('utf-8-sig'))
        z.writestr('사용 안내.txt','파일마다 독립적인 한 실험의 3,000행이 있습니다. 정답을 제외한 입력이 전체 원본과 일치하거나 한 파일에서 반복된 행은 같은 가설의 다른 시드 표본으로 보충했습니다. 원본 전체 대조를 거쳤으므로 이 파일로 독립 검증을 할 수 없습니다. 파일 간 중복이 가능해 합쳐 쓰지 마세요. 개인정보 보호를 보장하지 않습니다.'.encode('utf-8-sig'))
