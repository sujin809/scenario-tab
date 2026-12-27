import os, csv, xlsxwriter as xl
from pathlib import Path
from openpyxl import load_workbook
f=Path(os.environ['F'])/'Credit_1227_Results.xlsx'
def read(s):
    with open('audit/'+s+'.csv') as stream:
        return list(csv.DictReader(stream))
g=read('geometry'); t=read('task'); ks=read('k_review')
names=['한도 25만 · 사용률 31%','양수 청구 3개월 · 사용률 0.08%','전액 납부 4개월 · 사용률 2.6%','43세 · 사용률 72%','26세 · 사용률 69%']
methods={'type1':'Type 1 기존 분포 재현','type2':'Type 2 시나리오 적용','resample':'실제 행 복원추출','real':'실제 행만 학습','train':'실제 학습표','test':'가린 실제 집단'}
def name(d):return names[int(d['group'])]
def method(d):return methods[d['arm']]
def nums(d,l):return [float(d[k]) if d[k] else None for k in l.split()]
def mean(j,m,c):
    z=[float(x[c]) for x in g if x['arm']==m and int(x['group'])==j];return sum(z)/len(z)
order=[4,3,0,1,2]
a=xl.Workbook(f)
def fmt(**k):return a.add_format({'font_name':'Malgun Gothic','font_size':10,'valign':'vcenter',**k})
head=fmt(bg_color='#102E46',font_color='white',bold=True,font_size=15,indent=1)
sub=fmt(bg_color='#E5F4F0',font_color='#085C55',text_wrap=True,indent=1)
col=fmt(bold=True,bg_color='#1A506D',font_color='white',align='center',text_wrap=True)
styles={}
for i,color in enumerate(['#F1F6FA','#FFFFFF','#DEF5EF']):
    for tag,mask in [('n','#,##0'),('p','0.00%'),('d','0.0000'),('s','General'),('f','#,##0.0'),('v','+0.00;-0.00;0.00')]:
        styles[i,tag]=fmt(bg_color=color,num_format=mask,font_color='#0D544D' if i==2 else '#183750',bold=i==2,align='left' if tag=='s' else 'right',indent=1)
def sheet(title,desc,labels,rows,tags,widths,highlight=()):
    sh=a.add_worksheet(title); sh.hide_gridlines(2); sh.set_zoom(88)
    sh.set_tab_color('#007E78' if title in ['커버리지','연체 예측','군집 수 검토'] else '#31648A')
    assert all(len(r)==len(tags)==len(widths)==len(labels) for r in rows)
    sh.merge_range(0,0,0,len(labels)-1,'1227    /    Credit     '+title,head);sh.set_row(0,34)
    sh.merge_range(1,0,1,len(labels)-1,desc,sub); sh.set_row(1,41)
    for i,k in enumerate(labels):sh.set_column(i,i,widths[i]);sh.write(3,i,k,col)
    sh.set_row(3,35)
    for j,r in enumerate(rows):
        sh.set_row(j+4,25)
        for i,v in enumerate(r):sh.write(j+4,i,v,styles[2 if j in highlight else j%2,tags[i]])
    sh.freeze_panes(4,1);sh.autofilter(3,0,3+len(rows),len(labels)-1)
    sh.set_landscape();sh.fit_to_pages(1,1);sh.repeat_rows(0,3)
def summary(j):
    one,two=[mean(j,m,'coverage') for m in ['type1','type2']]
    return [names[j],mean(j,'type1','total'),one,two,100*(two-one),mean(j,'type1','covered'),mean(j,'type2','covered')]
raw=[summary(j) for j in order]
sheet('커버리지','각 집단을 한 번씩 가리고 유형별로 1만 행을 생성했다. 세 시드의 평균이며, 실제 고객의 다섯 번째 이웃 거리 안에 같은 집단의 합성 행이 있으면 커버로 집계했다. 집단 이름은 중앙값 기준이다.',
['가린 집단의 특징','고객 수','Type 1','Type 2','변화 (%p)','Type 1 평균 인원','Type 2 평균 인원'],raw+[['집단 단순 평균',None]+[sum(z[i] for z in raw)/5 for i in range(2,7)]],'snppvff',[36,13,15,15,15,21,21],[0,5])
tasks=[x for j in order for x in t if int(x['group'])==j]
for is_summary in [True,False]:
    rows=[[name(d),method(d)]+([] if is_summary else [int(d['seed'])])+nums(d,'total positive auc ap f1 review found precision recall') for d in tasks if (d['seed']=='0')==is_summary]
    sheet('연체 예측' if is_summary else '연체 예측 반복별','실제 행만 학습한 경우 외에는 1만 행을 추가했다. F1 기준은 0.5다. 상위 10% 인원은 소수점 아래를 버렸다. '+('세 XGBoost 모델의 예측 확률을 평균했다.' if is_summary else '각 시드의 개별 XGBoost 결과다.'),
    ['가린 집단','학습 방식']+([] if is_summary else ['시드'])+['고객 수','연체자 수','ROC AUC','평균 정밀도 AP','F1','상위 10% 인원','찾은 연체자','정밀도','재현율'],rows,('ss' if is_summary else 'ssn')+'nndddnnpp',[36,30]+([] if is_summary else [10])+[13,13,13,16,13,16,16,13,13],list(range(3,len(rows),4)))
sheet('커버리지 반복별','군집 일치를 요구하는 3번째, 5번째, 10번째 이웃 기준을 비교했다. 마지막 열은 주요 집단에서만 군집 일치 조건 없이 원래 입력 열 23개로 계산한 별도 값이다.',
['가린 집단','생성 방식','시드','고유 행 수','집단에 배정된 합성 행','가까운 합성 행 비율','커버 인원','이웃 3명','이웃 5명','이웃 10명','원래 입력 23개'],[[name(d),method(d)]+nums(d,'seed unique inside precision covered coverage3 coverage coverage10 full23') for d in g],'ssnnnpnpppp',[36,29,10,14,18,18,14,14,14,14,17])
sheet('군집 수 검토','고객 80%를 6회 재표집했다. ARI는 배정의 일치도다. 실루엣은 동일한 2,500명에서 계산했다. 본 실험은 5개로 미리 확정했으며, 이 표는 후속 선택 근거다.',
['군집 수','평균 ARI','최저 ARI','실루엣','가장 작은 집단','최소 집단 비율'],[nums(d,'K ari worst silhouette minimum min_fraction') for d in ks],'ndddnp',[16,18,18,19,21,21],[3])
sheet('주요 집단의 불확실성','가려 둔 6,942명을 2,000회 짝지어 복원추출했다. 95% 구간이 0을 포함한다. 고정한 세 모델의 확률 평균을 사용하며 재학습 불확실성은 제외했다.',
['비교 방식','기준 방식','차이의 단위','95% 하한','95% 상한'],[[methods[d['model']],methods[d['reference']],'AUC' if d['metric']=='auc' else '찾은 연체자 (명)']+nums(d,'low high') for d in read('bootstrap')],'sssdd',[31,31,24,19,19])
a.close()
book=load_workbook(f,read_only=True)
print([(s.title,s.max_row) for s in book]);print(list(book.worksheets[0].values)[4])
