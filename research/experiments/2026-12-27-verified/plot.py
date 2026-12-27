"""Identical panels use exactly the same coordinates and scale. No drawing-based scoring."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages

OUT=Path(os.environ['OUT'])
ROOT=Path(__file__).resolve().parent
RES=ROOT/'results'
FIG=ROOT/'figures'
ds=['Adult','Credit','Shoppers']
colors={'type1':'#1678B8','type2':'#9934BE','train':'#6B7D94','hidden':'#009373','control':'#DC7B17','real':'#008574'}
labels={'type1':'Type 1','type2':'Type 2 시도','train':'학습 실측','hidden':'가린 실측','control':'조건 일치 Type 1','real':'평가 실측'}
markers={'type1':'o','type2':'D','train':'o','hidden':'^','control':'s','real':'^'}
navy='#162E4C';slate='#46627C'
fonts=Path(os.environ.get('KRFONT','/usr/share/fonts/opentype/noto'))
def font(b=False):
    local=fonts/('krBold.otf' if b else 'krRegular.otf')
    return fm.FontProperties(fname=local if local.is_file() else fonts/('NotoSansCJK-Bold.ttc' if b else 'NotoSansCJK-Regular.ttc'))
def note(fig,x,y,s,size=12,b=False,c=navy,ha='left'):
    fig.text(x,y,s,fontproperties=font(b),size=size,color=c,va='center',ha=ha)
def legend(fig,tags,y):
    fig.legend([Line2D([0],[0],marker=markers[k],markerfacecolor=colors[k],ms=8,ls='',mec='none') for k in tags],
        [labels[k] for k in tags],ncol=len(tags),frameon=False,loc='center right',bbox_to_anchor=(.979,y),
        columnspacing=1.4,handletextpad=.35,prop=font(True))
def canvas(title,sub,tags,shape=(15,10)):
    f=plt.figure(figsize=shape,dpi=110)
    note(f,.035,.965,'SJDS    /    TYPE 1   ·   SHARED UMAP',11,True,'#008574')
    legend(f,tags,.96)
    note(f,.035,.911,title,22,True)
    note(f,.035,.864,sub,11,False,slate)
    return f
def panel(f,rect,arr,tags,title='',size=4):
    ax=f.add_axes(rect)
    ax.set_facecolor('#F7FAFD')
    vals=np.vstack(list(arr.values()))
    a,b=vals.min(0),vals.max(0)
    mid=(a+b)/2
    ratio=rect[2]*f.get_figwidth()/(rect[3]*f.get_figheight())
    dy=max(b[1]-a[1],(b[0]-a[0])/ratio)*.55
    ax.set(xlim=mid[0]+np.array([-1,1])*dy*ratio,ylim=mid[1]+np.array([-1,1])*dy,xticks=[],yticks=[])
    for spine in ax.spines.values():spine.set_color('#C8D7E3')
    for i,k in enumerate(tags):
        xy=arr[k]
        alpha=.27 if i==0 and len(tags)>1 else .45
        if k=='train':alpha=.16
        ax.scatter(*xy.T,s=size*(1.18 if k=='hidden' else 1),c=colors[k],marker=markers[k],edgecolors='none',alpha=alpha,rasterized=True)
    if title:ax.set_title(title,fontproperties=font(True),fontsize=12,color=navy,pad=7)
def save(f,pdf,k):
    f.savefig(FIG/f'{k}.png',dpi=142)
    pdf.savefig(f,dpi=145)
    plt.close(f)
def baseline(pdf):
    f=canvas('기존 분포 재현  |  Type 1과 평가 실측','데이터셋마다 Type 1 합성 10,000행으로만 UMAP을 학습한 뒤 평가용 실측을 투영했다.',['type1','real'],(15,10))
    for i,n in enumerate(ds):
        with np.load(OUT/n/'standard_map.npz') as arr:
            for j,tags in enumerate([['type1'],['real'],['type1','real']]):
                txt=['Type 1',f"평가 실측  {len(arr['real']):,}행",'겹쳐 보기'][j]
                panel(f,[.035+j*.314,.568-i*.256,.304,.218],arr,tags,n+'   ·   '+txt,3)
    note(f,.035,.022,'이 비교는 기존 벤치마크용 분할이다. 다음 페이지부터는 실제 군집 하나를 통째로 가린 실험을 보여준다.',10,False,slate)
    save(f,pdf,'Type1_UMAP')
def read(n,g):
    with np.load(OUT/n/f'fold{g}/fixed.npz') as a:return dict(a)
def main():
    scores=pd.read_csv(RES/'primary.csv')
    plans=pd.read_csv(RES/'cases.csv')
    with PdfPages(ROOT/'SJDS_verified_UMAP.pdf') as pdf:
        baseline(pdf)
        for n in ds:
            part=scores[scores.dataset==n].sort_values('fold')
            f=canvas(n+'  |  다섯 집단을 차례로 가린 결과','같은 가로줄의 네 그림은 Type 1 좌표를 공유한다. 가로줄이 바뀌면 학습표와 지도가 달라진다.',
                     ['type1','type2','hidden','control'],(16,14))
            for j,s in enumerate(['Type 1만 표시','Type 1과 Type 2','가린 실측과 Type 2','가린 실측과 조건 일치 재추출']):
                note(f,.268+.2*j,.825,s,12,True,ha='center')
            for i,row in enumerate(part.itertuples()):
                arr=read(n,row.fold)
                y=.656-i*.151
                name=row.group
                if len(name)>13:
                    mid=min([k for k,v in enumerate(name) if v==' '],key=lambda k:abs(k-len(name)/2))
                    name=name[:mid]+'\n'+name[mid+1:]
                note(f,.025,y+.106,name,11,True)
                note(f,.025,y+.061,f'가린 실측  {row.held:,}행',10,False,slate)
                note(f,.025,y+.036,f'복원율  {row.basic_coverage:.2%} → {row.ours_coverage:.2%}',10,True,'#007968')
                for j,tags in enumerate([['type1'],['type1','type2'],['hidden','type2'],['hidden','control']]):
                    panel(f,[.17+.2*j,y,.193,.142],arr,tags,size=2.45)
            note(f,.025,.025,'점은 시드 101의 결과다. 복원율은 시드 세 개의 평균이며 원래 특성 공간에서 계산했다. 왼쪽 수치는 Type 1, 오른쪽 수치는 Type 2 시도다.',10,False,slate)
            save(f,pdf,n+'_overview')
            for row in part.itertuples():
                arr=read(n,row.fold)
                cases=plans[(plans.dataset==n)&(plans.fold==row.fold)]
                fallback=cases.allocation.sum()==0
                f=canvas(n+'  |  '+row.group.removesuffix(' 집단')+' 집단을 가린 경우',
                     f'학습 {row.training:,}행   /   가린 실측 {row.held:,}행   /   방법별 3,000행   /   '+('모든 제안 보류 · 기본 합성 대체' if fallback else f'제안 {int((cases.allocation>0).sum())}개 반영')+
                     f'   /   전체 복원율   Type 1  {row.basic_coverage:.2%}     Type 2 시도  {row.ours_coverage:.2%}',['type1','type2','train','hidden','control'])
                for j,(tags,title) in enumerate([(['type1'],'기준 좌표  ·  Type 1'),(['type1','type2'],'Type 1과 Type 2 시도'),
                        (['train','hidden'],'학습 실측과 가린 실측'),(['hidden','type2'],'가린 실측과 Type 2 시도'),(['hidden','control'],'가린 실측과 동일 조건 재추출')]):
                    rect=[.035+j*.471,.458,.458,.344] if j<2 else [.035+(j-2)*.314,.157,.302,.245]
                    panel(f,rect,arr,tags,title,4.1 if j<2 else 3.3)
                for k,a in enumerate(cases.itertuples()):
                    note(f,.035,.124-.03*k,(f'{a.allocation:,}행' if a.allocation else '보류'),10,True,'#8930B5' if a.allocation else slate)
                    note(f,.098,.124-.03*k,a.scenario if a.allocation else a.omit,10)
                    note(f,.97,.124-.03*k,f'학습 {int(a.train_hits):,}건     가린 실측 {int(a.held_hits):,}건' if a.allocation else '검증 보류',10,False,slate,ha='right')
                note(f,.035,.023,'시드 101의 모든 행을 표시했다. 같은 좌표에 여러 행이 겹칠 수 있다. 고정된 지도에서의 거리는 신규성 판정에 쓰지 않았다.',9.5,False,slate)
                save(f,pdf,n+'_shared_'+str(row.fold+1))
            print(n,flush=True)
if __name__=='__main__':main()
