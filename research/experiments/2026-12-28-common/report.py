"""Calculation and presentation of macro means. No tuning or holdout-based selection."""
import pandas as pd
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parent
RES=BASE/'results'
DATA=['Credit','Adult','Shoppers']
K=['dataset','fold']
arms={'basic':'Type 1','matched':'조건 일치 재추출','ours':'Type 2'}
def read(name):
    return pd.read_csv(RES/f'{name}.csv')
groups=read('groups')
def with_group(x):
    return groups.merge(x.drop(columns=['group'],errors='ignore'),on=K,how='inner',validate='1:m')
def write(x,name):
    x.to_csv(RES/f'{name}.csv',index=False)
    return x
def wide(x,metric):
    return x.pivot(index=K,columns='arm',values=metric).reset_index().rename_axis(None,axis=1)
def fmt(x,d=4):
    return f'{x:.{d}f}' if not pd.isna(x) else '—'
def perc(x):
    return f'{x:.2%}' if not pd.isna(x) else '—'
def md(x):
    rows=[list(x),['---']*len(x.columns)]+x.astype(str).values.tolist()
    return '\n'.join('| '+' | '.join(line)+' |' for line in rows)
def rounded(frame,cols,pct=False):
    a=frame.copy()
    for col in cols:
        if col=='difference':a[col]=a[col].apply(lambda v:f'{v*100:+.2f}%p')
        else:a[col]=a[col].apply(perc if pct else fmt)
    return a
def utility():
    a=read('utility').query('scope=="집단별"')
    b=a[a.arm=='Type 2'][K+['task','eligible','positive','add_min','add_max','type1_lo','type1_hi']]
    x=with_group(b.merge(wide(a,'hits'),on=K,validate='1:1'))
    x['over_all']=x['Type 2']>x[['실측만','실측 재추출','Type 1','조건 일치 재추출']].max(axis=1)
    x['vs_type1']=x['Type 2']-x['Type 1']
    assert len(x)==15
    return write(x,'task_hits')
def primary():
    a=read('scores')
    per=write(with_group(a.groupby(K+['arm'],as_index=False)[['coverage','precision','pair','distinct_rows','unique','distance','real_distance']].mean()),'by_fold')
    summary=per.groupby(['dataset','arm'],as_index=False)[['coverage','precision','pair','distinct_rows','unique','distance','real_distance']].mean()
    summary=summary.set_index(['dataset','arm']).loc[[(n,k) for n in DATA for k in arms]].reset_index()
    cov=with_group(wide(per,'coverage'))
    cov['difference']=cov.ours-cov.basic
    write(cov,'recovery')
    return write(summary,'summary'),cov
def display():
    x=read('display_scores')
    y=with_group(wide(x,'coverage'))
    y['difference']=y['sparse']-y.extra
    return write(y,'coverage_20k')
def sheets(bench,expand,per,summary,util,big):
    cols={'dataset':'데이터셋','group':'가린 집단','method':'방법','source':'출처','held':'가린 행','training':'학습 행','balanced_n':'판별용 각 표본 수',
          'n':'행 수','eval_n':'평가 행','pair':'Pairwise TVD','c2st':'C2ST','auc':'AUC','f1':'F1','copy':'학습표 일치율',
          'ari':'군집 일치도','task':'예측 과제','eligible':'평가 대상','positive':'실제 양성','add_min':'최소 추가','add_max':'최대 추가',
          'type1_lo':'차이 하한','type1_hi':'차이 상한','over_all':'단독 1위','vs_type1':'기본 대비 적중 차이','arm':'방법','situation':'상황 가설',
          'condition':'실행 조건','scenario':'실행 조건','stakes':'판단에 미치는 영향','status':'진행 상태','note':'해석상 주의','reference':'기본 합성 9만 행 중',
          'hidden':'가린 표 중','planned':'계획량','actual':'실행량','train':'학습표 중','coverage':'복원율','precision':'정밀도',
          'distinct_rows':'전체 열 고유 비율','unique':'특성 고유 비율','distance':'합성 내부 거리','real_distance':'실측 내부 거리',
          'difference':'복원율 차이 (%p)','basic':'Type 1','ours':'Type 2','matched':'조건 일치 재추출','plain':'밀도 우선 없음','base':'기본 1만 행',
          'extra':'기본 2만 행','sparse':'저밀도 우선 혼합','equal_n':'동일 비교량','equal_pair':'미지정 쌍 TVD','equal_coverage':'해당 조건 복원율',
          'seed':'시드','train_match':'학습표 일치','hidden_match':'가린 표 일치','repeat':'특성 반복 수','additional':'추가 복원','covered':'총 복원','alone':'단독 복원','combined_precision':'합산 정밀도',
          'feature_unique':'고유 특성 수','size':'배정량','low':'저밀도 행','candidates':'후보 수','average_precision':'평균 정밀도','scope':'범위','hits':'100명 중 적중'}
    ev=read('evidence')
    equal=read('equal').groupby(K+['rank','arm'],as_index=False)[['equal_n','equal_pair','equal_coverage']].mean()
    equal=with_group(equal.merge(ev[K+['rank','condition']],on=K+['rank']))
    tab=[('실험 1 기존 벤치마크',bench),('실험 1 새 군집',with_group(expand)),('군집별 규모',with_group(read('splits'))),
        ('실험 2 요약',summary),('실험 2 집단별 복원',per),('가설 45개',ev),
        ('실험 2 상세',read('by_fold')),('조건별 동수 비교',equal),('학습표 일치',read('duplicates')[K+['group','seed','n','train_match','hidden_match','repeat']]),
        ('실험 3 상위 100명',util),('실험 3 상세',read('utility')[K+['group','scope','task','arm','eligible','positive','add_min','add_max','hits','auc','average_precision']]),
        ('2만 행 복원',big),('그림 시나리오',with_group(read('display')))]
    with pd.ExcelWriter(BASE/'Results.xlsx',engine='xlsxwriter',engine_kwargs={'options':{'strings_to_formulas':False,'strings_to_urls':False}}) as writer:
        book=writer.book
        head=book.add_format({'bold':True,'bg_color':'#17314A','font_color':'white','valign':'vcenter','align':'center'})
        cell={}
        for i,color in enumerate(['#FFFFFF','#EEF5F7']):
            for fmtcode in ['General','0.0000','0.00%','#,##0']:
                cell[i,fmtcode]=book.add_format({'bg_color':color,'font_color':'#17314A','valign':'vcenter','text_wrap':True,'num_format':fmtcode})
        for title,x in tab:
            x=x.drop(columns=['fold','rank'],errors='ignore').copy()
            if 'arm' in x:x['arm']=x.arm.replace(arms)
            if 'difference' in x:x['difference']=100*x['difference']
            if 'source' in x:x['source']=x.source.replace({'archived':'기존 기록','rerun':'재실행'})
            sheet=book.add_worksheet(title)
            sheet.freeze_panes(1,2);sheet.hide_gridlines(2);sheet.set_row(0,30)
            sheet.autofilter(0,0,len(x),len(x.columns)-1)
            for i in range(1,len(x)+1):sheet.set_row(i,75 if 'situation' in x else 42)
            for j,col in enumerate(x):
                hdr=cols.get(col,col)
                sheet.write(0,j,hdr,head)
                width={'group':36,'condition':50,'task':43,'situation':50,'note':49,'stakes':42,'status':32,'arm':24,'scenario':50}.get(col,max(15,len(hdr)*2.1+3))
                sheet.set_column(j,j,width)
                kind='0.00%' if col in ('basic','ours','matched','sparse','extra','base','plain','coverage','precision','distinct_rows','unique','equal_coverage','copy') else '0.0000' if x[col].dtype.kind=='f' and col not in ('reference','train','hidden','type1_lo','type1_hi') else '#,##0' if x[col].dtype.kind=='i' else 'General'
                for i,v in enumerate(x[col],1):
                    sheet.write(i,j,None if pd.isna(v) else v,cell[i%2,kind])

if __name__=='__main__':
    bench=read('benchmark');expand=read('benchmark_folds')
    summary,per=primary()
    util=utility()
    big=display()
    sheets(bench,expand,per,summary,util,big)
    a=read('evidence')
    result=['# 새 군집 실험 상세 결과','[연구 설계와 해석](README.md) · [결과표 내려받기](Results.xlsx) · [전체 15개 그림](Joint_UMAP_all.pdf)',
            '## 실험 1 · 기존 분포 재현',
            '기존 비교 조건에서 Ours는 Adaptive DAG를 새로 학습해 생성한 1만 행이다. CTGAN, TVAE, TabDDPM에는 당시 같은 분할의 기록을 썼다.',
            md(rounded(bench.rename(columns={'dataset':'표','method':'방법'})[['표','방법','pair','c2st','auc','f1']],['pair','c2st','auc','f1']).rename(columns={'pair':'Pairwise TVD ↓','c2st':'C2ST (0.5 기준)','auc':'AUC ↑','f1':'F1 ↑'})),
            '### 새 분할에서 Type 1과 가린 실측을 비교한 경우',
            '새로운 다섯 분할에서 동일 가중치로 평균했다. 훈련에서 빠진 집단과의 차이까지 반영하므로 위 벤치마크와 직접 순위를 매기지 않는다.',
            md(rounded(expand.groupby('dataset',as_index=False)[['pair','c2st','auc','f1']].mean(),['pair','c2st','auc','f1']).rename(columns={'dataset':'표','pair':'Pairwise TVD','c2st':'C2ST','auc':'AUC','f1':'F1'})),
            '## 실험 2 · 새 집단을 복원했는가',
            '각 분할에서 세 시드의 3천 행을 평가했다. 같은 조건 재추출은 제안과 같은 조건을 만족하는 별도의 Type 1 표본에서 뽑았다. 고유 비율은 실제 생성 행 수 중 중복을 제외한 비율이다. 쌍별 TVD는 시나리오가 지정한 열도 포함한다.',
            md(rounded(rounded(summary[['dataset','arm','coverage','precision','pair','distinct_rows']].replace({'arm':arms}),['coverage','precision','distinct_rows'],True),['pair']).rename(columns={'dataset':'표','arm':'방법','coverage':'복원율 ↑','precision':'정밀도 ↑','pair':'쌍별 TVD ↓','distinct_rows':'고유 행 비율'})),
            '### 군집별 복원율',
            md(rounded(per,['basic','matched','ours','difference'],True).drop(columns='fold').rename(columns={'dataset':'표','group':'가린 집단',**arms,'difference':'Type 2 − Type 1'})),
            '### 학습표 0건 명세 전부',
            md(a.loc[a.train==0,['dataset','group','condition','reference','hidden','status']].rename(columns={'dataset':'표','group':'가린 집단','condition':'통계로 정한 조건','reference':'기본 합성 9만 행 중','hidden':'가린 실측 중','status':'실행 상태'})),
            '## 실험 3 · 실제 대상자 100명을 골랐을 때 적중 수',
            '세 시드의 예측 확률을 평균했다. 적중 차이는 Type 2를 추가했을 때의 적중 수에서 Type 1을 추가했을 때의 적중 수를 뺀 값이다. 구간은 평가 행을 2천 번 짝지어 다시 뽑은 95% 구간이다. 적격 추가량이 0인 경우 다섯 방법 모두 같은 학습표를 쓴다.']
    util['추가량']=util.apply(lambda r:f"{r.add_min:,}~{r.add_max:,}" if r.add_min!=r.add_max else f"{r.add_min:,}",axis=1)
    util['차이 [95% 구간]']=util.apply(lambda r:f"{r.vs_type1:+d} [{r.type1_lo:+.2f}, {r.type1_hi:+.2f}]",axis=1)
    for n in DATA:
        result.extend(['### '+n,md(util.loc[util.dataset==n,['group','task','추가량','실측만','실측 재추출','Type 1','조건 일치 재추출','Type 2','차이 [95% 구간]']].rename(columns={'group':'가린 집단','task':'예측 과제'}))])
    result.extend(['## 그림에 사용한 2만 행의 복원율',
           '첫 1만 행은 같은 Type 1이다. 나머지 1만 행을 Type 1으로 채운 경우, 시나리오에 따라 뽑은 경우, 같은 시나리오에서 저밀도 후보를 먼저 뽑은 경우를 비교한다. 실험 2의 세 시드 평균과 구분한다.',
           md(rounded(big,['base','extra','plain','sparse','difference'],True).drop(columns='fold').rename(columns={'dataset':'표','group':'가린 집단','base':'첫 1만 행','extra':'Type 1만 2만 행','plain':'Type 2 혼합','sparse':'저밀도 우선 혼합','difference':'저밀도 혼합 − Type 1만'}))])
    (BASE/'REPORT.md').write_text('\n\n'.join(result)+'\n')
