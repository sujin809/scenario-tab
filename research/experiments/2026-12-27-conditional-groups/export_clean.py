"""Private delivery copies only. Uses full real predictor rows AFTER all scientific evaluation."""
from collisions import schema,keyed,flags
from conditional import Cohort
from recovery import LABELS
from tables import *
from propose import getplans,library,states
from prepare import RES
from sjds.common import violations
from multiprocessing import get_context
import zipfile,io
CLEAN=OUT/'delivery'
def export(task):
    name,g=task
    folder=OUT/name/f'fold{g}'
    t=schema(name)
    predictor=[k for k in t if k!=TARGET[name]]
    forbidden=keyed(t[predictor])
    train,plans=getplans(name,g)
    cat=library(name,train)
    dst=CLEAN/name/(LABELS[name][g]+' 제외')
    dst.mkdir(parents=True,exist_ok=True)
    model=None
    records=[]
    for rank,plan in enumerate(plans,1):
        p=plan['triple']
        fitted=False
        for seed in SEEDS:
            z=pd.read_pickle(folder/f'{seed}_{rank}.pkl')
            allowed=~flags(z[predictor],forbidden)
            kept=z.loc[allowed].drop_duplicates(subset=predictor).copy()
            initial=len(kept)
            draw=0
            while len(kept)<N:
                if model is None:model=Cohort(name,train)
                if not fitted:
                    model.fit(p)
                    fitted=True
                draw+=1
                assert draw<=150,(name,g,rank,len(kept))
                y,_=model.sample(seed+draw*100000,rank)
                y=y[~flags(y[predictor],forbidden)]
                kept=pd.concat([kept,y],ignore_index=True).drop_duplicates(subset=predictor).iloc[:N].copy()
            kept=kept.sample(frac=1,random_state=seed+1100).reset_index(drop=True)
            file=dst/f'제안 {rank}순위_시드 {seed}.csv'
            kept.to_csv(file,index=False,encoding='utf-8-sig')
            restored=pd.read_csv(file,dtype={k:str for k in t.select_dtypes('object')},float_precision='round_trip',keep_default_na=False)
            pd.testing.assert_frame_equal(restored,kept,check_exact=True)
            assert (states(restored,cat,p)==7).all() and not violations(restored,metadata(name)['rules']).any()
            # Independent relational check following serialization; no hash-only equality test.
            overlap=restored.merge(t,how='inner',on=predictor)
            assert overlap.empty and not restored.duplicated(predictor).any() and len(kept)==N
            records.append(dict(dataset=name,fold=g,group=LABELS[name][g],rank=rank,seed=seed,
                scenario=' · '.join(cat[k][0] for k in p.split('+')),schema_size=len(t.columns),removed_real=N-int(allowed.sum()),
                removed_repeat=int(allowed.sum())-initial,refilled=N-initial,batches=draw,rows=len(kept),
                real_matches=0,feature_matches=0,within_table_duplicates=0,file=file.relative_to(CLEAN).as_posix()))
    print(name,g,max(x['batches'] for x in records),flush=True)
    return records

def package(d):
    d.to_csv(RES/'delivery.csv',index=False)
    index=d[['dataset','group','rank','scenario','seed','rows','file']].copy()
    index.columns=['데이터셋','가린 집단','제안 순위','생성 조건','시드','행 수','파일']
    index.to_csv(CLEAN/'파일 목록.csv',index=False,encoding='utf-8-sig')
    (CLEAN/'사용 안내.txt').write_text('''시나리오에 따라 생성한 Type 2 전용 합성표

각 파일은 독립된 한 실험 조건으로 3,000행입니다. 제안 순위와 시드는 파일 목록에서 확인할 수 있습니다.
모든 생성 열이 원본과 같은 행과 정답을 제외하고 원본과 같은 행을 제외했습니다. 각 파일 안에서도 정답 외 특성이 중복되지 않습니다.
서로 다른 실험 파일 사이의 중복은 제한하지 않았습니다. 통합 학습표로 합치지 마세요.
Adult는 13열, Credit은 24열, Shoppers는 17열입니다. 원자료에서 모델이 쓰지 않은 표본 가중치·학력 중복 열, 식별자, PageValues는 들어 있지 않습니다.
실험 후 학습과 평가용 원본 전체를 기준으로 일치 행을 제외하고 같은 시나리오에서 부족한 수만큼 새로 뽑았습니다.
따라서 독립 평가용 표가 아닙니다. 보고서의 주결과는 이 사후 처리 전 실험을 사용합니다.
일치 행을 제거해도 유사 행이나 재식별 가능성이 없어지는 것은 아닙니다.
''',encoding='utf-8-sig')
    archive=OUT/'SJDS_Type2_checked.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for item in list(d.file)+['파일 목록.csv','사용 안내.txt']:z.write(CLEAN/item,item)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist())==137
    print(archive,archive.stat().st_size,flush=True)

if __name__=='__main__':
    CLEAN.mkdir(exist_ok=True)
    tasks=[(n,g) for n in NAMES for g in range(5)]
    with get_context('fork').Pool(3) as p:
        rows=[r for results in p.map(export,tasks) for r in results]
    package(pd.DataFrame(rows))
