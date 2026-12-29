"""Same map for every mask. Clearly distinguish projected draws and real recoveries."""
import sys
from dataclasses import dataclass
from matplotlib.colors import to_rgba
from plots import (HERE, WORK, NAMES, INK, MUTED, EDGE, GRAY, GREEN, ORANGE, PURPLE,
                   line, label, plt, PdfPages, pd, np, Line2D)
from plot_mask import boundary, dots, AXES
from pathlib import Path
import os
SRC=Path(os.environ['NEW'])
COLORS=['#1369B5','#CD5A41','#078478','#8551A7','#AC7600']
P=pd.read_csv(HERE/'results/profiles.csv')
P['short']=P.profile.replace({
 '납부 이력이 있고 전액 납부가 잦은 고객':'전액 납부가 잦은 고객',
 '고용 형태와 직종을 모두 미기재한 응답자':'고용 형태·직종 모두 미기재',
 '민간 부문에서 일하는 배우자 동거 기혼 남성':'민간 부문 기혼 남성 · 배우자 동거',
 '민간 부문에서 일하는 미혼·이혼 여성':'민간 부문 미혼·이혼 여성',
 '운영체제 코드 3을 쓴 평일 재방문자':'평일 재방문 · 운영체제 코드 3',
 '브라우저 코드 1을 쓴 평일 재방문자':'평일 재방문 · 브라우저 코드 1'
})


@dataclass
class Atlas:
    n: str
    pooled: bool

    def __post_init__(self):
        split = np.load(SRC/f'{self.n}_split.npz')
        self.ids = split['labels']
        self.profiles = P[P.dataset == self.n]
        self.centers = split['centers']
        if self.pooled:
            from map_scores import RATIO, limits
            from pooled_map import digest
            # Imported historical plot modules set a serif family without Korean glyphs.
            plt.rcParams.update({'font.family':'Noto Sans CJK JP', 'pdf.fonttype':3})
            self.ratio = RATIO
            with np.load(WORK/f'{self.n}_pooled.npz') as z:
                self.real, self.gen = z['real'], z['draws']
            self.limits = limits(np.vstack((self.real, self.gen.reshape(-1, 2))))
            stats = pd.read_csv(HERE/'results/joint_90000.csv')
            stats = stats[stats.dataset == self.n]
            assert stats.real_xy_sha256.eq(digest(self.real)).all()
            np.testing.assert_allclose(stats[['xmin','xmax','ymin','ymax']], [self.limits]*5)
        else:
            self.ratio = 1.78
            self.real = split['real']
            self.gen = np.stack([np.load(WORK/f'{self.n}_{g}/fixed90.npy') for g in range(5)])
            ax = AXES.loc[self.n]
            # Expand symmetrically to include any new outer points.
            pts = np.vstack([self.real, self.gen.reshape(-1, 2), [[ax.xmin,ax.ymin],[ax.xmax,ax.ymax]]])
            a, b = (pts.min(0)+pts.max(0))/2
            r = .52*max(np.ptp(pts[:,0])/self.ratio, np.ptp(pts[:,1]))
            self.limits = a-r*self.ratio, a+r*self.ratio, b-r, b+r
        self.near = []
        self.hit = []
        self.train = []
        for g in range(5):
            folder = WORK/f'{self.n}_{g}'
            ix = np.load(folder/'indices.npz')
            np.testing.assert_array_equal(ix['test'], np.flatnonzero(self.ids==g))
            self.train.append(ix['train'])
            self.hit.append(np.load(folder/'hits90.npy'))
            self.near.append(np.load(folder/('pooled_near.npy' if self.pooled else 'near90000.npy')))
            assert len(self.hit[g]) == len(self.near[g]) == (self.ids==g).sum()
            a,b,c,d = self.limits
            for arr in (self.gen[g], self.real):
                assert (arr.min(0)>=[a,c]).all() and (arr.max(0)<=[b,d]).all()
        assert self.gen.shape == (5,90000,2)


def panel(fig, atlas, g, kind, x, y, w, h):
    # Same units in both directions and the very same viewport for every panel.
    fw, fh = fig.get_size_inches()
    pw = min(w*fw, h*fh*atlas.ratio)
    ph = pw/atlas.ratio
    ax = fig.add_axes([x+(w-pw/fw)/2, y+(h-ph/fh)/2, pw/fw, ph/fh])
    a,b,c,d = atlas.limits
    ax.set(xlim=(a,b), ylim=(c,d), xticks=[], yticks=[], facecolor='#FAFCFE')
    for spine in ax.spines.values():
        spine.set_color(EDGE)
    scale = (pw/5.4)**2
    size = {'Credit':2.6, 'Adult':2.2, 'Shoppers':4.3}[atlas.n]*scale
    real = atlas.real
    rng = np.random.default_rng(1227)
    if kind == 'all':
        order = rng.permutation(len(real))
        ax.scatter(*real[order].T, s=size, c=np.asarray(COLORS)[atlas.ids[order]],
                   alpha=.74, edgecolors='none', lw=0, rasterized=True)
        return
    held = real[atlas.ids==g]
    if not atlas.pooled:
        xg,yg,dist = boundary(atlas.centers,g,atlas.limits)
        ax.contour(xg,yg,dist,levels=[0],colors=['#DB966B'],linewidths=.8,linestyles='dashed')
    dots(ax,real[atlas.train[g]],'#8095AB',size,.41 if kind=='hidden' else .28)
    if kind=='hidden':
        dots(ax,held,ORANGE,size*1.53,.82)
    elif kind in ('map','recovery'):
        match = atlas.near[g] if kind=='map' else atlas.hit[g]
        order = rng.permutation(len(held))
        palette = np.array([to_rgba(ORANGE,.74),to_rgba(GREEN,.94)])
        ax.scatter(*held[order].T,c=palette[match[order].astype(int)],s=size*1.7,
                   edgecolors='none',lw=0,rasterized=True)
    elif kind=='overlay':
        arr = np.vstack([held,atlas.gen[g]])
        order = rng.permutation(len(arr))
        palette = np.array([to_rgba(ORANGE,.93),to_rgba(PURPLE,.29)])
        tag = (order>=len(held)).astype(int)
        ax.scatter(*arr[order].T,c=palette[tag],s=np.array([size*1.8,scale*1.65])[tag],
                   edgecolors='none',lw=0,rasterized=True)
    else:
        raise ValueError(kind)


def legend(fig,y,include_hit=True):
    items = [(GRAY,'학습 실측'),(ORANGE,'가린 실측'),(PURPLE,'Type 2 합성 90,000행')]
    if include_hit:
        items.append((GREEN,'가린 실측 중 복원한 행'))
    fig.legend([Line2D([],[],marker='o',ms=9,ls='',color=c) for c,_ in items],[s for _,s in items],
               loc='center', bbox_to_anchor=(.5,y), ncol=len(items), handlelength=.8,
               fontsize=13, frameon=False, columnspacing=3.3, labelcolor=INK)


def rate(x):
    return f'{x:.2%}' if 0 < x < .001 else f'{x:.1%}'


def overview(atlas):
    fig = plt.figure(figsize=(17,24),facecolor='white')
    title = 'Joint UMAP' if atlas.pooled else '군집을 나눴던 UMAP'
    label(fig,.033,.972,atlas.n+'    /    가린 군집을 Type 2가 얼마나 덮었나?',25,INK,'bold')
    label(fig,.967,.972,title,17,MUTED,'bold','right')
    panel(fig,atlas,0,'all',.031,.784,.388,.169)
    label(fig,.451,.939,'실제 다섯 군집과 대표 특징',16,INK,'bold')
    for x,text in zip([.765,.849,.93],['군집 안','군집 밖','가린 실측']):
        label(fig,x,.938,text,12,MUTED,'bold','center')
    for row in atlas.profiles.itertuples():
        y = .914-row.fold*.024
        label(fig,.451,y,'●',15,COLORS[row.fold])
        label(fig,.472,y,row.short,12,INK,'bold')
        for x,s in zip([.765,.849,.93],[f'{row.share:.1%}',rate(row.outside),f'{row.held:,}건']):
            label(fig,x,y,s,12,INK,'normal','center')
    label(fig,.451,.791,'안팎의 비율은 해당 특징을 모두 갖춘 실측의 비율이다. 군집 이름은 생성 후에 붙였다.',11,MUTED)
    line(fig,.774)
    legend(fig,.757)
    for x,t in zip([.184,.50,.816],['학습에서 가린 군집','같은 좌표에 Type 2를 추가','원래 변수로 확인한 복원']):
        label(fig,x,.733,t,15,INK,'bold','center')
    for row in atlas.profiles.itertuples():
        g = row.fold
        y = .589-.133*g
        hit, near = atlas.hit[g], atlas.near[g]
        messages = [row.short,f'지도에서 근접   {near.sum():,}건  ({rate(near.mean())})',
                    f'원래 변수에서 복원   {hit.sum():,}건  ({rate(hit.mean())})']
        for x,kind,msg,color in zip([.033,.349,.665],['hidden','overlay','recovery'],
                                   messages,[INK,PURPLE,GREEN]):
            label(fig,x+.151,y+.122,msg,12,color,'bold','center')
            panel(fig,atlas,g,kind,x,y,.302,.109)
    line(fig,.045)
    label(fig,.5,.029,'각 줄에서 한 군집을 통째로 뺐다. 모든 칸에서 실측의 위치와 축 범위는 같다. 오른쪽의 주황색은 원래 변수에서 복원하지 못한 실측이다.',11.7,MUTED,'normal','center')
    label(fig,.5,.013,('전체 실측과 합성 45만 행을 함께 배치했다. 지도에서 가깝게 보여도 원래 변수에서 가까운지는 따로 확인해야 한다.' if atlas.pooled else
                        '점선은 기존 군집의 경계다. 좌표를 고정하고 합성 행을 추가했다. 지도에서의 근접과 원래 변수에서의 복원은 서로 다를 수 있다.'),11.7,MUTED,'normal','center')
    return fig


def detail(atlas,row):
    g = row.fold
    near,hit = atlas.near[g],atlas.hit[g]
    fig = plt.figure(figsize=(16,13),facecolor='white')
    label(fig,.033,.961,atlas.n+'    /    '+row.short+' 중심 군집을 가린 경우',22,INK,'bold')
    label(fig,.967,.96,f'가린 실측 {len(hit):,}건',15,MUTED,'bold','right')
    label(fig,.033,.918,f'이름 속 특징을 모두 갖춘 비율은 이 군집에서 {row.share:.1%}, 나머지에서 {rate(row.outside)}다. 다섯 번의 실험에 같은 Joint UMAP을 사용했다.',13,MUTED)
    legend(fig,.875)
    titles=['가린 군집과 나머지 네 군집','가린 군집 위에 Type 2를 겹친 모습',
            f'지도에서 근접한 실측    {near.sum():,}건 ({rate(near.mean())})',
            f'원래 변수에서 복원한 실측    {hit.sum():,}건 ({rate(hit.mean())})']
    for j,kind in enumerate(['hidden','overlay','map','recovery']):
        x = .033+.476*(j%2)
        y = .481-.391*(j//2)
        panel(fig,atlas,g,kind,x,y,.456,.34)
        label(fig,x+.228,y+.364,titles[j],15,[INK,PURPLE,GREEN,GREEN][j],'bold','center')
    line(fig,.074)
    label(fig,.033,.049,'아래 두 그림에서 초록색은 해당 기준을 충족한 실측이고 주황색은 나머지다. 가린 실측의 다섯 번째 이웃 반경과 합성 행 주변의 실측 15건을 확인했다.',12,MUTED)
    label(fig,.033,.021,f'두 기준 모두 충족  {(near&hit).sum():,}건       지도에서만 근접  {(near&~hit).sum():,}건       원래 변수에서만 복원  {(hit&~near).sum():,}건       두 기준 모두 미충족  {(~hit&~near).sum():,}건',13,INK,'bold')
    return fig


def draw(pooled):
    name = 'Joint_UMAP_90000' if pooled else 'Original_UMAP_90000'
    with PdfPages(HERE/(name+'.pdf')) as pdf:
        for n in NAMES:
            atlas = Atlas(n,pooled)
            fig = overview(atlas)
            fig.savefig(HERE/'figures'/f'{n}_{name}.png',dpi=145)
            pdf.savefig(fig,dpi=165)
            plt.close(fig)
            print('Saved',name,n,flush=True)
    if pooled:
        with PdfPages(HERE/'Joint_UMAP_by_group.pdf') as pdf:
            for n in NAMES:
                atlas = Atlas(n,True)
                for row in atlas.profiles.itertuples():
                    fig = detail(atlas,row)
                    pdf.savefig(fig,dpi=150)
                    plt.close(fig)


if __name__=='__main__':
    for mode in sys.argv[1:] or ['fixed','joint']:
        assert mode in ('fixed','joint')
        draw(mode=='joint')
