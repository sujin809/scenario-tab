"""UMAPs of only the two selected zero-observation cases absent from the prior three proposals."""
from charts import *
from proposal import library,states,load,SRC
import pickle
def illustrate(n,g):
    t=load(n,g)
    h=pd.read_pickle(SRC/n/f'hidden{g}.pkl')
    d=OUT/n/f'fold{g}'
    cases=pd.read_csv(RES/'relationships.csv')
    row=cases.query('dataset==@n and fold==@g and not previously_selected and train_hits==0').iloc[0]
    j=int(row['rank'])
    u,labels,z,joint=read(n)
    c=library(n,t)
    match=states(h,c,row.triple)==7
    tags=np.concatenate([np.full(len(pd.read_pickle(d/f'101_part{r}.pkl')),r) for r in (1,2,3)])
    selected=pd.Series(tags).sample(frac=1,random_state=212).to_numpy()==j
    for arm,idx in [('1',1),('match1',3)]:
        assert (states(pd.read_pickle(d/f'101_{arm}.pkl').iloc[selected],c,row.triple)==7).all()
    assert selected.sum()==row.n and match.sum()==row.held_hits
    real=u[labels==g][match]
    f=page('미팅 자료    /    학습에서 관측되지 않은 집단',n+'   |   '+row.scenario,
       f'학습 실측 0 / {len(t):,}행       가린 실측 {len(real):,} / {len(h):,}행       별도 Type 1 표본 {row.reference_hits:,} / 90,000행       시나리오 배정량 {row.n:,}행')
    explain(f,.057,.79,AZURE,'o','학습에 남은 실측')
    explain(f,.293,.79,GREEN,'^','가설에 해당한 가린 실측')
    explain(f,.557,.79,GOLD,'s','같은 조건의 Type 1 재추출')
    explain(f,.824,.79,VIOLET,'D','이번 조건부 생성')
    for i,title in enumerate(['실측에서 빠진 위치','같은 조건의 Type 1과 비교','이번 Type 2와 비교']):
        x=.042+i*.309
        txt(f,x+.147,.725,title,15,NAVY,True,'center')
        ax=view(f,[x,.352,.293,.342],joint)
        if not i:cloud(ax,u[labels!=g],AZURE,size=1.6,alpha=.27)
        else:cloud(ax,u,'#A7B9CA',size=1.1,alpha=.15)
        cloud(ax,real,GREEN,'^',5.5,.42)
        if i:cloud(ax,z[g,3 if i==1 else 1,selected],GOLD if i==1 else VIOLET,'s' if i==1 else 'D',6,.48)
        txt(f,x+.147,.316,[f'가린 실측의 {len(real)/len(h):.2%}가 조건 충족',f'조건 일치 실측의 {row.matched_coverage:.2%} 복원',f'조건 일치 실측의 {row.ours_coverage:.2%} 복원'][i],13,TEAL,True,'center')
    box(f,.042,.098,.91,.17,LIGHT)
    txt(f,.064,.229,'생성에 지정하지 않은 관계도 실제와 같았을까?',16,NAVY,True)
    txt(f,.064,.18,f'{row.x} 여부에 따라 ‘{row.y}’ 비율이 얼마나 달라지는지 비교했다.',13,SECOND)
    txt(f,.064,.13,f'학습 전체 {row.base*100:+.2f}%p     →     실제 해당자 {row.real*100:+.2f}%p      /      같은 조건의 Type 1 {row.matched*100:+.2f}%p      /      Type 2 {row.generated*100:+.2f}%p',14,TEAL,True)
    save(f,n+'_case','해당 시나리오에 배정된 행만 첫 시드의 좌표에 표시했다. 복원율은 세 시드 평균이고 관계는 세 시드의 합성 행을 합쳐 계산했다. 가설은 평가 전에 선택했다.')
if __name__=='__main__':
    illustrate('Credit',2)
    illustrate('Adult',4)
