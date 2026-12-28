"""Create the meeting workbook with labeled aggregate tables only."""
import pandas as pd
from summarize_results import R,read
import numpy as np

book=pd.ExcelWriter(R.parent/'Results.xlsx',engine='xlsxwriter',engine_kwargs={'options':{'strings_to_formulas':False,'strings_to_urls':False}})
wb=book.book
def fmt(**x):return wb.add_format({'font_name':'Malgun Gothic','font_size':10,'valign':'vcenter',**x})
title=fmt(bg_color='#152F47',font_color='white',font_size=14,bold=True,indent=1)
note=fmt(bg_color='#E0F2EF',font_color='#14554E',indent=1)
head=fmt(bg_color='#006C66',font_color='white',bold=True,text_wrap=True,align='center')
def sheet(name,text,x,large=(),pct=()):
    ws=wb.add_worksheet(name)
    ws.hide_gridlines(2)
    ws.set_tab_color('#006C66')
    ws.merge_range(0,0,0,max(5,len(x.columns)-1),name,title)
    ws.merge_range(1,0,1,max(5,len(x.columns)-1),text,note)
    ws.set_row(0,35)
    ws.set_row(1,28)
    ws.set_row(2,38)
    ws.freeze_panes(3,2)
    ws.autofilter(2,0,2+len(x),len(x.columns)-1)
    styles={}
    for j,col in enumerate(x.columns):
        long=col in large
        ws.write(2,j,col,head)
        ws.set_column(j,j,46 if long else 17)
        for i,val in enumerate(x[col]):
            num='0.00%' if col in pct else '0.0000' if isinstance(val,float) and not val.is_integer() else 'General'
            k=i%2,long,num
            if k not in styles:
                styles[k]=fmt(bg_color=['#F1F6F9','#FFFFFF'][i%2],font_color='#193651',
                              text_wrap=True,align='left' if long else 'center',num_format=num)
            ws.set_row(i+3,57 if large else 27)
            ws.write(i+3,j,None if pd.isna(val) else val,styles[k])
a=read('overview')
keys=['dataset','group','context','train','all_pairs','hidden','type1_pool','budget','type2_hits','type2_once','type2_always','type2_precision','resample_always','type1_always','status','source','question']
a=a[keys].copy()
a.columns=['데이터셋','가린 군집','세 조건','학습 건수','두 조건씩 최소 건수','가린 실측','기본 9만 행 중 일치','평가 구분','세 번의 도달 수','한 번 이상 도달','세 번 모두 도달','가까운 합성 비율','조건 재추출 반복 도달','기본 합성 반복 도달','학습 근거','제안 원문','측정할 가설']
for data,name in [(a[a['학습 건수']==0],'실험 2 미관측 사례'),(a,'실험 2 전체 제안')]:
    sheet(name,'가린 실측 중 같은 조건과 거리 기준을 모두 충족한 고유 기록 수다. 소량 진단은 본 실험에서 제외한다.',data,
          ['가린 군집','세 조건','제안 원문','측정할 가설'],['가까운 합성 비율'])
x=read('benchmark')[['dataset','method','source','pair','c2st','auc','f1']].copy()
x.columns=['데이터셋','방법','출처','Pairwise TVD','C2ST','AUC','F1']
sheet('실험 1 기본 생성','Ours만 재실행했다. 외부 방법은 같은 표준 벤치마크의 보관 점수다.',x)
x=read('tasks')[['dataset','group','task','eligible','add_min','add_max','실측만','실측 재추출','Type 1','조건 일치 재추출','Type 2','gain','type1_lo','type1_hi']].copy()
x.columns=['데이터셋','가린 군집','예측 과제','평가 대상','최소 추가','최대 추가','실측만','실측 재추출','Type 1','조건 재추출','Type 2','Type 1 대비','95% 하한','95% 상한']
sheet('실험 3 집단별 예측','상위 100명의 적중 수다. 추가 0행 과제는 증강 효과 평가에서 제외한다.',x,['가린 군집','예측 과제'])
for name,tag,text in [
('직전과 비교','paired','같은 명세와 같은 실측을 사용했다. 보조 행동 오차는 자료가 충분한 경우에 해석한다.'),
('고유 입력과 도달 확률','exact_budget','서로 다른 입력을 똑같은 수로 맞춘 뒤 가린 실측에 도달하는 비율의 기댓값이다.'),
('기본 생성 분할별','benchmark_folds','전체 군집을 가렸을 때의 Ours 결과다. 표준 비교와 분리한다.'),
('근거와 보류','contract','full, half1, half2는 학습표 전체와 두 절반에서 확인한 값이다.'),
('목표와 반영','changes','goal은 목표, pre와 post는 조정 전후 측정치다.'),
('생성별 도달','cases','같은 조건을 만족한 가린 실측과의 근접성을 검사했다.'),
('고유 입력 동수 비교','equal','시드마다 고유 입력 수를 맞춰 10회씩 재표집했다.'),
('지정하지 않은 행동','behavior','assessable은 비교에 필요한 자료가 각각 20건 이상인 경우다.'),
('직접 비교 세 가설','matched','eligible은 학습 비교 상대가 있는 행 수다.'),
('사후 전수 검사','intersections','exact는 같은 세 값을 유지한 반복 도달이다. 사전에 제안한 사례와 구분한다.'),
('군집 전체 보조 결과','scores','가린 전체에 대한 결과다. basic은 Type 1, matched는 조건 재추출, ours는 Type 2다.'),
('예측 상세','utility','세 시드의 예측 확률 평균을 사용한다.')]:
    sheet(name,text,read(tag),['task','group','source','context','question'])
book.close()
