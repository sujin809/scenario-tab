"""Paired comparison of the four non-resampled arms, drawn from public counts."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd
R=Path(__file__).resolve().parent/'results'
def read(tag):
    return pd.read_csv(R/(tag+'.csv'))

table=read('summary')
s=table.query('task=="자체 제안" and dataset=="세 표 합계"').iloc[0]
ink='#192f48'
muted='#506782'
styles=[('ordinary','일반 Type 1','#2475a8'),('tail','저밀도 우선 Type 1','#0f7e82'),
        ('plain','밀도 선택 전 시나리오','#8568a7'),('scenario','Type 2','#64379b')]
plt.rcParams.update({'font.family':'Noto Sans CJK JP','text.color':ink})
fig=plt.figure(figsize=(13.7,5.3))
fig.text(.027,.884,'학습표로 제안한 시나리오가 실제 사례를 얼마나 더 채웠나',size=20,weight='bold')
fig.text(.028,.788,'세 데이터셋 15개 분할    /    초기 Type 1은 10,000행, 각 방식은 9,000행을 추가했다.',size=12,color=muted)
for j,(title,key,total) in enumerate([('저밀도 합성 행 비율','low',1),('놓친 저밀도 실측 중 도달','rare',s.low_missed),
                                 ('놓친 전체 실측 중 도달','added',s.missed)]):
    left=.186+.268*j
    fig.text(left,.652,title,size=13.3,weight='bold')
    ax=fig.add_axes([left,.245,.245,.378])
    ax.set(xlim=(0,1.54),ylim=(-.5,3.5))
    ax.axis('off')
    for i,(arm,label,color) in enumerate(styles):
        val=s[arm+'_'+key]
        if not j:
            ax.text(-.06,3-i,label,ha='right',va='center',color=ink,size=12,weight='bold' if i==3 else 'normal')
        ax.barh(3-i,1,color='#e9eff4',height=.44)
        ax.barh(3-i,val/total,color=color,height=.44)
        ax.text(1.045,3-i,f'{val:.1%}' if j==0 else f'{int(val)} / {int(total)}',va='center',size=11.5,
                weight='bold' if i==3 else 'normal',color=ink)
num=table.query('task=="자체 제안" and dataset=="Shoppers"').iloc[0].low_missed
fig.text(.028,.128,f'제안 조건을 만족한 실측 {int(s.held):,}건 중 새 Type 1이 놓친 {int(s.missed):,}건을 기준으로 비교했다.',weight='bold',size=13.1)
fig.text(.028,.048,f'저밀도 실측 {int(s.low_missed):,}건 중 {int(num):,}건이 Shoppers다. 행동 검증이 보류된 시나리오도 포함한다. 도달 여부는 투영 전 특성으로 판정했다.',size=10.7,color=muted)
fig.savefig(R.parent/'figures'/'coverage.png',dpi=180)
plt.close(fig)
