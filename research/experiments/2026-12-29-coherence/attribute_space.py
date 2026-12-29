"""A descriptive view, with visible categorical axes and no coordinate optimization."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from split_data import raw
from coverage_panels import (HERE, WORK, SRC, NAMES, P, COLORS, INK, MUTED, EDGE,
                             GREEN, ORANGE, PURPLE, plt, PdfPages, label, line)
from matplotlib.colors import to_rgba

AGE=['30세 미만','30대','40대','50세 이상']
STATUS=['미혼','기혼','기타']
SEX=['여성','남성']
DEVICE=['그 외','운영체제 3','브라우저 1','둘 다']
X={'Credit':['미사용','전액','이월','연체','혼합'],
   'Adult':['민간\n기능직 등','민간\n그 외','공공','자영업','기타','미기재'],
   'Shoppers':['2','3','5','6','7','8','9','10','11','12']}
M=['Feb','Mar','May','June','Jul','Aug','Sep','Oct','Nov','Dec']


def groups(n):
    if n=='Shoppers':
        return [a+' · '+b+' · '+c for a in ['신규','재방문','기타'] for b in ['계정 미방문','계정 방문'] for c in DEVICE]
    return [a+' · '+b+' · '+c for a in STATUS for b in SEX for c in AGE]


def codes(n,t):
    if n=='Shoppers':
        col=pd.Categorical(t.Month,M).codes
        visit=np.select([t.VisitorType=='New_Visitor',t.VisitorType=='Returning_Visitor'],[0,1],2)
        device=t.OperatingSystems.eq('3').astype(int)+2*t.Browser.eq('1').astype(int)
        row=visit*8+t.Administrative.gt(0).astype(int)*4+device
    else:
        if n=='Credit':
            pay=t[['PAY_6','PAY_5','PAY_4','PAY_3','PAY_2']]
            counts=[pay.apply(lambda x:x.str.contains(s,regex=False)).sum(axis=1).ge(3)
                    for s in ('no consumption','paid in full','revolving credit','delay')]
            col=np.select(counts,range(4),4)
            marital=np.select([t.MARRIAGE=='single',t.MARRIAGE=='married'],[0,1],2)
            sex=t.SEX.eq('male')
            age=t.AGE
        else:
            private=t.workclass.eq('Private')
            skilled=t.occupation.isin(['Craft-repair','Machine-op-inspct'])
            col=np.select([private&skilled,private,t.workclass.str.endswith('-gov'),
                           t.workclass.str.startswith('Self-emp'),t.workclass.eq('?')],[0,1,2,3,5],4)
            marital=np.select([t['marital-status']=='Never-married',
                               t['marital-status'].isin(['Married-civ-spouse','Married-AF-spouse'])],[0,1],2)
            sex=t.sex.eq('Male')
            age=t.age
        row=marital*8+sex.astype(int)*4+np.digitize(age,[30,40,50])
    assert min(col)>=0 and max(col)<len(X[n]) and min(row)>=0 and max(row)<24
    return np.asarray(row*len(X[n])+col,int)


def calculate(n):
    s=np.load(SRC/f'{n}_split.npz')
    labels=s['labels']
    key=codes(n,raw(n))
    m=24*len(X[n])
    count=lambda x:np.bincount(x,minlength=m)
    class_counts=np.stack([count(key[labels==g]) for g in range(5)])
    # Can a held real row's coarse attributes distinguish its UMAP cluster?
    pred=np.full(len(key),-1)
    for a,b in StratifiedKFold(n_splits=5,shuffle=True,random_state=1227).split(key,labels):
        hist=np.stack([count(key[a][labels[a]==g]) for g in range(5)])
        pred[b]=(hist/hist.sum(1)[:,None]).argmax(axis=0)[key[b]]
        pred[b[hist.sum(0)[key[b]]==0]]=-1
    records=[]
    palette=[]
    for g in range(5):
        folder=WORK/f'{n}_{g}'
        z=pd.concat([pd.read_pickle(folder/k) for k in ('two.pkl','more2.pkl','more3.pkl')],ignore_index=True)
        synth=codes(n,z)
        train=count(key[np.load(folder/'indices.npz')['train']])
        held=class_counts[g]
        empty=(train==0)&(held>0)
        for k in (30000,60000,90000):
            gen=count(synth[:k])
            inside=(gen>0)&(held>0)
            records.append(dict(dataset=n,fold=g,draws=k,held=held.sum(),cells=(held>0).sum(),
                generated_cells=(gen>0).sum(),covered_cells=inside.sum(),extra_cells=((gen>0)&(held==0)).sum(),
                covered=held[inside].sum(),absent_cells=empty.sum(),new_hits=(empty&inside).sum(),
                absent_real=held[empty].sum(),absent_reached=held[inside&empty].sum(),
                mass_overlap=np.minimum(held/held.sum(),gen/k).sum(),
                recognition=(pred[labels==g]==g).mean()))
        palette.append((held,gen,empty))
    return pd.DataFrame(records),class_counts,palette


def page(n,df,hist,palette):
    fig=plt.figure(figsize=(20,12.8),facecolor='white')
    label(fig,.03,.947,n+'    /    가린 군집의 특징 조합이 합성표에도 나타날까?',27,INK,'bold')
    row_names=groups(n)
    desc={'Credit':'가로는 4~8월 중 세 달 이상 나타난 상환 상태다. 해당 상태가 없으면 혼합으로 묶었다.',
          'Adult':'가로는 고용 형태다. 민간 기능직 등은 기능직과 기계 조작직을 합쳤다. 기혼은 배우자와 동거하는 경우다.',
          'Shoppers':'가로는 방문 월이다. 둘 다는 운영체제 코드 3과 브라우저 코드 1을 함께 쓴 경우다.'}
    label(fig,.03,.895,desc[n]+'   세로는 실제 행의 공통 특징이다.',15,MUTED)
    df=df[df.draws==90000].set_index('fold')
    label(fig,.97,.944,'특징으로 군집 구별   '+f'{df.recognition.mean():.1%}',16,MUTED,'bold','right')
    for x,c,txt in [(.03,GREEN,'가린 실측과 Type 2 모두 있음'),(.29,ORANGE,'가린 실측만 있음'),
                    (.49,PURPLE,'Type 2만 있음'),(.67,INK,'검은 테두리는 학습표에 없던 가린 조합')]:
        label(fig,x,.844,'■' if x<.6 else '□',18,c,'bold')
        label(fig,x+.018,.844,txt,13,INK)
    line(fig,.814)
    labels={'Credit':['미혼 여성\n이월 빈번','기혼 고객\n이월 빈번','청구·연체\n반복','전액 납부\n빈번','여성\n미사용 빈번'],
            'Adult':['직종·고용 형태\n미기재','민간 부문\n미혼·이혼 여성','미혼 남성','민간 부문\n기혼 남성','고졸 기혼 남성\n기능·기계 조작직'],
            'Shoppers':['5월 재방문','11월 재방문','평일 재방문\n운영체제 3','신규 방문\n계정 페이지 열람','평일 재방문\n브라우저 1']}[n]
    for j in range(6):
        left=.159+.137*j
        xx=left+.0615
        label(fig,xx,.773,'실측의 최다 군집' if not j else labels[j-1],13,INK if not j else COLORS[j-1],'bold','center')
        ax=fig.add_axes([left,.181,.123,.535])
        if j:
            held,gen,empty=palette[j-1]
            colors=np.where((held>0)&(gen>0),GREEN,np.where(held>0,ORANGE,np.where(gen>0,PURPLE,'#f1f4f7')))
            rgba=np.array([to_rgba(c) for c in colors])
            pos=df.loc[j-1]
            label(fig,xx,.106,f'{int(pos.covered_cells)} / {int(pos.cells)}칸',14,INK,'bold','center')
            label(fig,xx,.073,f'{pos.mass_overlap:.1%}',13,MUTED,'normal','center')
        else:
            winner=hist.argmax(axis=0)
            rgba=np.array([to_rgba(COLORS[k]) if total else to_rgba('#f1f4f7') for k,total in zip(winner,hist.sum(0))])
            label(fig,xx,.106,'가린 칸 중 일치',12,INK,'bold','center')
            label(fig,xx,.073,'비중까지 겹친 정도',12,MUTED,'normal','center')
        width=len(X[n])
        ax.imshow(rgba.reshape(24,width,4),interpolation='none',aspect='auto',origin='upper')
        ax.set_xticks(np.arange(width),X[n],fontsize=10)
        ax.set_yticks(np.arange(24),row_names if j==0 else ['']*24,fontsize=11)
        ax.tick_params(length=0,labelcolor=INK,pad=5)
        for k in range(1,24):ax.axhline(k-.5,lw=2.6 if k%4==0 else .7,c='white')
        for k in range(1,width):ax.axvline(k-.5,lw=.7,c='white')
        if j:
            for pos in np.flatnonzero(empty):
                r,c=divmod(pos,width)
                ax.add_patch(plt.Rectangle((c-.47,r-.47),.94,.94,fill=False,lw=1.3,ec=INK))
        for spine in ax.spines.values():spine.set_visible(False)
    label(fig,.03,.03,'각 열은 해당 군집을 가리고 생성한 9만 행을 사용한다. 한 칸에 한 행만 생겨도 일치로 센다. 아래 비중은 각 칸에서 두 표의 상대 빈도 중 작은 값을 합했다. 다른 변수까지 비슷해야 하는 복원율과 구분한다.',12,MUTED)
    return fig


if __name__=='__main__':
    outputs=[]
    with PdfPages('Attribute_space.pdf') as pdf:
        for name in NAMES:
            d,a,b=calculate(name)
            outputs.append(d)
            f=page(name,d,a,b)
            f.savefig(f'figures/{name}_attributes.png',dpi=125)
            pdf.savefig(f,dpi=150)
            plt.close(f)
    pd.concat(outputs).to_csv(HERE/'results/attribute_space.csv',index=False)
