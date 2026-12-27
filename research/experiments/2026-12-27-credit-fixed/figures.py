from method import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
font=fm.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name()
plt.rcParams.update({'font.family':font,'axes.unicode_minus':False,'pdf.fonttype':42})
out=Path(os.environ['F'])
navy='#102E46'; muted='#46637B'; blue='#2855B5'; green='#008275'; ochre='#DC7417'; bg='#F4F7FA'
def heading(f,headline,sub):
    f.text(.037,.958,headline,ha='left',va='top',fontsize=21,weight='bold',color=navy)
    f.text(.038,.886,sub,ha='left',va='top',fontsize=12,color=muted)
def scatter(ax,a,c,size,alpha):
    ax.scatter(*a.T, s=size, c=c,alpha=alpha,edgecolors='none',rasterized=True)
def plot(f,idx,lim):
    ax=f.add_axes([.035+idx*.317,.205,.298,.497])
    ax.set_facecolor(bg)
    ax.spines[:].set_visible(False); ax.set_xticks([]);ax.set_yticks([])
    ax.set_xlim(*lim[0]);ax.set_ylim(*lim[1]);ax.set_aspect('equal',adjustable='box')
    ax.set_anchor('C')
    return ax
def legend(f,x,labels,colors):
    for offset,label,c in zip(x,labels,colors):
        f.add_artist(Line2D([offset],[.776],color=c,marker='o',linestyle='None',markersize=8,transform=f.transFigure))
        f.text(offset+.011,.776,label,ha='left',va='center',fontsize=11,color=navy,weight='bold')
def export(f,name):
    f.savefig(out/(name+'.png'),facecolor='white',dpi=174)
    f.savefig('scores/'+name+'.pdf',facecolor='white',dpi=150)
    f.savefig('scores/'+name+'_preview.png',facecolor='white',dpi=80)
    plt.close(f)
def main():
    g=int(np.random.default_rng(cfg['primary_split_seed']).integers(5))
    y=np.load('hidden/group.npy');u=np.load('scores/map.npy');assert u.shape==(50000,2)
    ref=u[:len(y)];a,b=np.split(u[len(y):],2)
    h=ref[y==g]; tr=ref[y!=g]
    lim=np.stack([u.min(0)-.7,u.max(0)+.7],axis=1)
    geo=pd.read_csv(f'scores/geometry{g}.csv')
    ta,tb=geo[geo.seed==101].to_dict('records')
    f=plt.figure(figsize=(15,7.0))
    heading(f,'가려 둔 실제 고객과 합성 고객은 어디에서 겹칠까?','Credit    /    한도 사용률이 높은 젊은 고객층 6,942명을 제외하고 학습    ·    동일한 UMAP 좌표에서 비교')
    legend(f,[.044,.205,.39,.59],['학습 고객 23,058명','가려 둔 고객 6,942명','기존 분포 재현 10,000행','시나리오 적용 10,000행'],['#8D9EAF',ochre,blue,green])
    for i,(title,dots,col) in enumerate([('실제 데이터',tr,'#849BB0'),('Type 1   기존 분포 재현',a,blue),('Type 2   시나리오 적용',b,green)]):
        ax=plot(f,i,lim)
        if i==0:
            scatter(ax,dots,col,2.0,.34);scatter(ax,h,ochre,2.6,.54)
        else:
            scatter(ax,h,ochre,3.2,.57);scatter(ax,dots,col,2.7,.46)
        ax.set_title(title,fontsize=13,pad=6,color=navy,weight='bold')
        cap=['학습에서 제외한 한 집단을 주황색으로 표시','가린 집단으로 분류된 합성 행  '+str(ta['inside'])+'개','가린 집단으로 분류된 합성 행  '+str(tb['inside'])+'개'][i]
        f.text(.184+i*.317,.159,cap,ha='center',fontsize=11,color=navy,weight='bold')
    f.text(.037,.064,'첫 번째 반복 결과  ·  실제 30,000행과 합성 20,000행을 함께 투영했다. 커버리지는 UMAP 좌표 대신 군집을 나눈 7개 특성에서 측정했다.',fontsize=10.8,color=muted)
    export(f,'Credit_1227_UMAP')
    f=plt.figure(figsize=(15,7.0))
    ca,cb=[np.load(f'scores/covered_101_type{i}.npy') for i in (1,2)]
    labels=['가까운 합성 고객 없음','Type 1 커버','Type 2 커버','두 방식 모두 커버 (오른쪽 그림)']
    legend(f,[.044,.255,.422,.60],labels,['#BAC6D1',blue,green,'#623C85'])
    heading(f,'가린 고객 중 누가 합성 고객과 가까웠을까?','점 하나가 가려 둔 실제 고객 한 명이다. 오른쪽 그림에서 두 방식이 각각 놓친 고객을 비교할 수 있다.')
    limh=np.stack([h.min(0)-.5,h.max(0)+.5],axis=1)
    for i,(title,mask,c) in enumerate([('Type 1   기존 분포 재현',ca,blue),('Type 2   시나리오 적용',cb,green),('두 방식의 차이',ca|cb,navy)]):
        ax=plot(f,i,limh)
        scatter(ax,h[~mask],'#B3C1CF',3.4,.6)
        if i<2:
            scatter(ax,h[mask],c,4.4,.72)
            cap=f'{mask.sum():,}명  /  {mask.mean():.2%}'
        else:
            scatter(ax,h[ca&cb],'#623C85',4,.57)
            scatter(ax,h[ca&~cb],blue,5,.8);scatter(ax,h[cb&~ca],green,5,.8)
            cap=f'Type 2만 {(cb&~ca).sum():,}명   ·   Type 1만 {(ca&~cb).sum():,}명'
        ax.set_title(title,fontsize=13,pad=6,color=navy,weight='bold')
        f.text(.184+i*.317,.159,cap,ha='center',fontsize=12,color=c,weight='bold')
    f.text(.037,.064,'첫 번째 반복 결과  ·  같은 군집에 속한 합성 고객이 실제 고객의 다섯 번째 이웃만큼 가깝거나 더 가까우면 커버된 것으로 센다.',fontsize=10.8,color=muted)
    export(f,'Credit_1227_Coverage')
if __name__=='__main__':main()
