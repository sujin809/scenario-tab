"""Reviewer workbook and shared-coordinate UMAP appendix."""
import pandas as pd,numpy as np
from pathlib import Path
import os,fitz,zipfile
from openpyxl import load_workbook
base=Path(__file__).resolve().parent
r=base/'results'
file=base/'SJDS_tables.xlsx'
def read(k):return pd.read_csv(r/(k+'.csv'))
with pd.ExcelWriter(file,engine='xlsxwriter',engine_kwargs={'options':{'strings_to_urls':False,'strings_to_formulas':False}}) as w:
    b=w.book
    fmt=lambda **kw:b.add_format({'font_name':'맑은 고딕','valign':'vcenter',**kw})
    title=fmt(font_color='white',bg_color='#142840',font_size=14,bold=True)
    header=fmt(font_color='white',bg_color='#00776F',bold=True)
    pc=fmt(num_format='0.00%')
    num=fmt(num_format='0.0000')
    def sheet(k,caption,f,percent=()):
        f=f.copy()
        f.to_excel(w,sheet_name=k,startrow=2,index=False,header=False)
        ws=w.sheets[k]
        ws.hide_gridlines(2)
        ws.set_row(0,32);ws.set_row(1,26)
        ws.merge_range(0,0,0,len(f.columns)-1,caption,title)
        ws.freeze_panes(2,2);ws.autofilter(1,0,len(f)+1,len(f.columns)-1)
        for i,x in enumerate(f.columns):
            ws.write(1,i,x,header)
            width=max(13,len(x.encode())*.82+6)
            if f[x].dtype==object:width=max(width,min(84,max(map(lambda a:len(str(a).encode())*.74+3,f[x]))))
            ws.set_column(i,i,width,pc if x in percent else num if f[x].dtype.kind=='f' else None)
        ws.set_landscape();ws.fit_to_pages(1,0)
    a=read('primary')
    key=['basic_coverage','previous_coverage','matched_coverage','ours_coverage','previous_precision','ours_precision','ours_unique']
    t=a.groupby('dataset')[key].mean()
    t.loc['전체 평균']=t.mean()
    t=t.reset_index()
    t.columns=['표','Type 1 커버리지','직전 단일 가설','조건 일치 재추출','세 가설 혼합','직전 정밀도','이번 정밀도','고유 평가 특성']
    sheet('실험 요약','가린 실제 군집 전체를 기준으로 분할별 세 번의 평균에 같은 가중치를 부여했다.',t,t.columns[1:])
    q=read('relationships').query('train_hits==0')
    f=q[['dataset','group','scenario','previously_selected','training','train_hits','held','held_hits','reference_hits','n','matched_coverage','ours_coverage','matched_equal_coverage','ours_equal_coverage']].copy()
    f.columns=['표','가린 집단','제안한 조건','직전에도 선택','학습 인원','학습 일치','가린 인원','가린 일치','Type 1 9만 행에서 일치','배정량','재추출 복원율','이번 복원율','행 수 일치 기본','행 수 일치 이번']
    sheet('미관측 제안 14개','같은 조건을 만족하는 가린 실제 행을 분모로 계산했다. 제안별로 겹치는 사람이 있을 수 있다.',f,f.columns[-4:])
    f=q[['dataset','scenario','x','y','forecast','sufficient','correct','comparable','base','real','generated','matched','rebalanced']].copy()
    f['forecast']=f.forecast.map({'higher':'증가','lower':'감소'})
    f.columns=['표','제안한 조건','기준 행동','비교할 행동','예측','평가 가능','방향 적중','방법 비교 가능','전체 학습','가린 실측','이번 생성','같은 조건의 기본','구성비도 일치']
    sheet('관계 검증','기준 행동 유무에 따른 비교 행동의 비율 차이. 빈 칸은 계산 불가 또는 표본 부족이다.',f,f.columns[-5:])
    f=read('utility_primary').query('scope=="집단별"')[['dataset','group','task','real_hits','repeat_hits','basic_hits','matched_hits','hits','type1_lo','type1_hi','won']]
    f.columns=['표','가린 집단','과제','실측만','실측 반복','Type 1','조건 재추출','Type 2','기본 대비 하한','기본 대비 상한','단독 1위']
    sheet('집단별 예측','예측 상위 100명 중 실제 양성 수와 Type 1 대비 95% 구간',f)
    for p in sorted(r.glob('*.csv')):sheet(p.stem,'SJDS    /    '+p.stem,pd.read_csv(p))
wb=load_workbook(file,read_only=True)
assert len(wb.sheetnames)==23 and wb.worksheets[1].max_row==16
doc=fitz.open()
toc=[]
for n in ['Credit','Adult','Shoppers']:
    for j in ['overview']+[f'shared_{k}' for k in range(1,6)]:
        pg=doc.new_page(width=1200,height=847.5)
        pg.insert_image(pg.rect,filename=str(base/'figures'/f'{n}_{j}.png'))
        if j=='overview':toc.append([1,n,len(doc)])
        else:toc.append([2,a[a.dataset==n].iloc[int(j[-1])-1].group,len(doc)])
doc.set_toc(toc)
doc.save(Path(os.environ['OUT'])/'SJDS_UMAP.pdf',deflate=True,garbage=4)
print(len(wb.sheetnames),'sheets', len(doc),'maps')
