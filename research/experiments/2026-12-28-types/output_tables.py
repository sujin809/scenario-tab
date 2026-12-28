"""Public case summaries; counts are per specification, not per generated row."""
from pathlib import Path
import numpy as np
import pandas as pd
R=Path(__file__).parent/'results'
def read(tag):return pd.read_csv(R/f'{tag}.csv')
K=['branch','dataset','fold','rank']
def summarize():
    s=read('selected')
    c=read('cases')
    stages=read('adjustment')
    f=read('equal').pivot(index=K+['seed'],columns='arm',values=['equal_n','expected_reach','pair'])
    f.columns=[('pool' if b=='후보' else 'type2')+'_'+a for a,b in f.columns]
    f=f.groupby(level=K).mean().reset_index()
    a=c.merge(s[K+['source','question','status']],on=K,validate='1:1')
    a=a.join(stages[stages.process=='조정'].groupby(K).size().rename('adjusted'),on=K)
    a['adjusted']=a.adjusted.fillna(0).astype(int)
    a['precision']=a.ours_near/a.ours_generated
    a['distinct_pct']=a.ours_unique/a['size']
    a['new_condition_held']=a.hidden>0
    a=a.merge(f,on=K,how='left',validate='1:1')
    a.to_csv(R/'scenario_evaluation.csv',index=False)
    out=[]
    for side,t in a.groupby('branch'):
        for n in ['Credit','Adult','Shoppers','All']:
            x=t if n=='All' else t[t.dataset==n]
            out.append(dict(branch=side,dataset=n,proposals=45 if n=='All' else 15,selected=len(x),rows=x.ours_generated.sum(),
                      hidden_present=sum(x.hidden>0),multiple_held=sum(x.distinct_held>=2),
                      reached_once=sum(x.ours_once>0),repeated=sum(x.ours_repeat>0),multiple_repeated=sum(x.ours_repeat>=2),
                      repeated_all_values_known=sum(x.ours_known_repeat>0),
                      multiple_held_repeated=sum((x.distinct_held>=2)&(x.ours_repeat>0)),
                      supported_type1=sum(x.type1_pool>0),matched_repeated=sum(x.matched_repeat>0),
                      real_repeated=sum(x.real_repeat>0) if side=='A' else np.nan,
                      basic_repeated=sum(x.basic_repeat>0),
                      diversity=x.distinct_pct.mean(),precision=x.ours_near.sum()/x.ours_generated.sum(),
                      fair_specs=x.type2_equal_n.notna().sum(),type2_expected=x.type2_expected_reach.mean(),
                      pool_expected=x.pool_expected_reach.mean(),type2_pair=x.type2_pair.mean(),pool_pair=x.pool_pair.mean()))
    pd.DataFrame(out).to_csv(R/'summary.csv',index=False)
    u=read('utility')
    u=u[u.scope=='집단별']
    tasks=u.pivot(index=['branch','dataset','group','fold','task'],columns='arm',values='hits').reset_index()
    tasks=tasks.merge(u.loc[u.arm=='Type 2',['branch','dataset','fold','eligible','add_min','add_max','type1_lo','type1_hi']])
    tasks['gain']=tasks['Type 2']-tasks['Type 1']
    tasks['comparable']=tasks.add_max>0
    tasks['best']=tasks['Type 2']>tasks[['실측만','실측 재추출','조건 일치 재추출','Type 1']].max(axis=1)
    tasks.sort_values(['branch','dataset','fold']).to_csv(R/'tasks.csv',index=False)
    print(pd.DataFrame(out).round(5).to_string(index=False))
    print(tasks[tasks.comparable].groupby(['branch','gain']).size())
    print(tasks.query('best')[['branch','dataset','group','task','Type 2','Type 1','type1_lo','type1_hi']])
    print('nonzero interval',tasks[(tasks.type1_lo>0)|(tasks.type1_hi<0)].shape)
    print('train and test copies',read('seeds').groupby('branch')[['train_copies','hidden_copies']].sum())

def workbook():
    sheets=[]
    for side in ['B','A']:
        t=read('scenario_evaluation').query('branch==@side').copy()
        t=t[['dataset','group','condition','train','min_pair','type1_pool','hidden','distinct_held','ours_hits','ours_once','ours_repeat',
             'ours_known_repeat','matched_repeat','real_repeat','ours_near','ours_generated','precision','distinct_pct',
             'type2_equal_n','type2_expected_reach','pool_expected_reach','source','question','status','adjusted']]
        t.columns=['표','가린 군집','생성 조건','학습 건수','쌍별 최소 건수','기본 9만 행 중 일치','가린 실측','가린 고유 입력','시드별 도달','한 번 이상 도달','세 번 모두 도달',
             '개별 값도 학습에 남은 반복 도달','조건 합성 재추출 반복','조건 실측 재추출 반복','가까운 합성 행','합성 행','가까운 합성 비율','고유 입력 비율',
             '동수 비교 행 수','동수 기대 도달률','기본 합성 동수 기대 도달률','제안 원문','검증 행동','방향 검토','조정 횟수']
        sheets.append(('실험 2 유형 '+side,t,'같은 실측을 중복 집계하지 않는다. 생성 조건의 한 행이 하나의 명세다. 빈칸은 비교 대상이 없거나 해당되지 않는다.'))
    x=read('summary')[['branch','dataset','proposals','selected','hidden_present','reached_once','repeated','multiple_repeated','multiple_held_repeated','supported_type1','matched_repeated']]
    x.columns=['유형','표','기존 제안','실행 명세','가린 실측 존재','1회 이상 도달','같은 실측 반복 도달','2건 이상에 반복 도달','다수 실측 중 하나 이상 반복 도달','기본 합성에 존재','조건 재추출 반복']
    sheets.insert(0,('실험 2 요약',x,'단위는 명세 수다. 각 유형에 별도 예산을 배정했다. 매번 3천 행씩 15개 분할과 세 시드에 걸쳐 유형별 13만 5천 행이다.'))
    x=read('tasks')[['branch','dataset','group','task','eligible','add_min','add_max','실측만','실측 재추출','Type 1','조건 일치 재추출','Type 2','gain','type1_lo','type1_hi']]
    x.columns=['유형','표','가린 군집','예측 과제','평가 대상','최소 추가','최대 추가','실측만','실측 재추출','Type 1','조건 재추출','해당 Type 2','Type 1 대비','95% 하한','95% 상한']
    sheets.append(('실험 3 집단별 예측',x,'상위 100명 중 적중 수다. 추가 0행의 경우는 효용 비교에서 제외한다. 적격 행 수를 각 유형 안에서 맞췄다.'))
    x=read('benchmark')[['dataset','method','source','pair','c2st','auc','f1']]
    x.columns=['표','방법','출처','Pairwise TVD','C2ST','AUC','F1']
    sheets.append(('실험 1 기본 생성',x,'Ours만 같은 표준 벤치마크에서 다시 생성했다. 나머지는 이전 비교 점수다.'))
    for name,tag,note in [
        ('가설과 선택','selected','source는 원문이고 condition은 통계 탐색을 통해 붙인 측정 범위다.'),
        ('시도와 보류','attempts','같은 문장에서 다음 후보로 넘어간 경우도 포함했다.'),
        ('고유 입력 동수','equal','기대 도달률은 비복원 추출 확률이다. pair는 낮을수록 가깝다.'),
        ('제약 밖 행동','behavior','관측 수가 적으면 방향을 평가하지 않는다.'),
        ('생성별 도달','seeds','한 번의 실행에서 명세별로 센 값이다.'),
        ('행동 조정','adjustment','세 번의 생성에서 조정한 경우와 보류 이유를 기록했다.'),
        ('군집 분할 기본 생성','benchmark_folds','가린 군집 전체와 기본 합성의 비교다.'),
        ('예측 상세','utility','각 유형의 모델을 따로 학습했다.')]:
        sheets.append((name,read(tag),note))
    with pd.ExcelWriter(R.parent/'Results.xlsx',engine='xlsxwriter',engine_kwargs={'options':{'strings_to_formulas':False,'strings_to_urls':False}}) as writer:
        wb=writer.book
        def fmt(**x):return wb.add_format({'font_name':'Malgun Gothic','font_size':10,'valign':'vcenter',**x})
        head=fmt(bg_color='#123250',font_color='white',bold=True,text_wrap=True,align='center')
        for name,frame,note in sheets:
            ws=wb.add_worksheet(name)
            color='#007568' if not name.endswith(' A') else '#8039A4'
            ws.hide_gridlines(2)
            ws.set_tab_color(color)
            ws.merge_range(0,0,0,len(frame.columns)-1,name,fmt(bg_color=color,font_color='white',bold=True,font_size=14,indent=1))
            ws.merge_range(1,0,1,len(frame.columns)-1,note,fmt(bg_color='#EFF4F7',font_color='#1D4558',indent=1))
            ws.set_row(0,34);ws.set_row(1,29);ws.set_row(2,42)
            ws.freeze_panes(3,3 if '유형' in name else 2)
            ws.autofilter(2,0,len(frame)+2,len(frame.columns)-1)
            styles={}
            for j,col in enumerate(frame):
                wide=col in ['가린 군집','생성 조건','제안 원문','검증 행동','예측 과제','source','question','group','task','condition','triple','result']
                ws.set_column(j,j,43 if wide else 17)
                ws.write(2,j,col,head)
                for i,value in enumerate(frame[col]):
                    number='0.00%' if col.endswith(('도달률','비율')) else '0.0000' if isinstance(value,float) and not value.is_integer() else 'General'
                    key=(i%2,wide,number)
                    if key not in styles:styles[key]=fmt(text_wrap=True,bg_color=['#F4F8FA','#FFFFFF'][i%2],num_format=number,align='left' if wide else 'center')
                    ws.set_row(i+3,55 if len(frame)>12 else 30)
                    ws.write(i+3,j,None if pd.isna(value) else value,styles[key])
if __name__=='__main__':summarize();workbook()
