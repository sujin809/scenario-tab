from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
from scipy.ndimage import gaussian_filter,map_coordinates
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
import pandas as pd,numpy as np
from PIL import Image
R=Path(__file__).parent
titles={'adult':'Adult','default':'Credit','shoppers':'Shoppers'}
ink='#182940';colors={0:'#445065',1:'#176EB3',3:'#009174'}
labels={0:'Real train',1:'Type 1',3:'Type 3'}
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':'#bac6d1','xtick.color':'#586877','ytick.color':'#586877'})
def save(fig,stem):
 for ext in ['png','pdf']:fig.savefig(R/(stem+'.'+ext),dpi=235,facecolor='white')
 im=Image.open(R/(stem+'.png'));im.thumbnail((950,700));im.save('/private/tmp/'+stem+'.png')
 plt.close(fig)
def kde(bg,allxy):
 lo=allxy.min(0);hi=allxy.max(0);span=hi-lo
 # Isotropic Gaussian smoothing on a regular grid, set from the training cloud alone
 bw=np.mean(bg.std(axis=0))*len(bg)**(-1/6)*.52
 pad=np.maximum(span*.045,4.2*bw);lo-=pad;hi+=pad
 edges=[np.linspace(a,b,501) for a,b in zip(lo,hi)]
 step=(hi-lo)/500
 density=gaussian_filter(np.histogram2d(*bg.T,bins=edges)[0],bw/step,mode='constant')
 vals=np.sort(density.ravel())[::-1];frac=np.cumsum(vals)/vals.sum()
 levels=vals[np.searchsorted(frac,[.95,.8,.5])]
 centers=[(e[1:]+e[:-1])/2 for e in edges]
 den=map_coordinates(density,((allxy-lo)/step-.5).T,order=1)
 return centers,density.T,levels,den,bw
rows=[];detail=[];sensitivity=[]
fig2,bx=plt.subplots(1,3,figsize=(15.4,4.8));fig2.subplots_adjust(left=.06,right=.983,bottom=.21,top=.72,wspace=.2)
fig2.suptitle('Distance to the 30th nearest training row',fontsize=21,fontweight='bold',y=.985)
fig2.legend(handles=[Line2D([],[],color=colors[j],label=labels[j],lw=2.7) for j in [0,1,3]]+[Line2D([],[],color='#b9582a',ls='--',label='Real train · 95th percentile')],ncol=4,loc='upper center',bbox_to_anchor=(.5,.904),frameon=False,fontsize=12)
for ax,(m,title) in zip(bx,titles.items()):
 p=R/m;d=pd.read_csv(p/'knn.csv');n=(d.group==0).sum();g=d.group.to_numpy()
 assert d.groupby('group').size().to_dict()=={0:n,1:10000,3:10000}
 cut=np.quantile(d.d30[:n],.95)
 for k in [10,30,50]:
  vals=d[f'd{k}'];threshold=np.quantile(vals[:n],.95)
  for j in [0,1,3]:
   v=vals[g==j];sensitivity.append(dict(dataset=title,k=k,group=j,n=len(v),cut=threshold,median=v.median(),sparse=(v>threshold).mean()))
 for c,sub in d[d.group==3].groupby('card'):
  detail.append(dict(dataset=title,card=c,n=len(sub),radius=sub.d30.median(),sparse=(sub.d30>cut).mean()))
 ax.axvspan(1,10,color='#fff4e9');ax.axvline(1,ls='--',color='#b9582a',lw=1.4)
 for j in [0,1,3]:
  v=np.sort(d.d30[g==j]/cut);ax.step(v,np.arange(1,len(v)+1)/len(v),color=colors[j],where='post',lw=2.25)
  ax.scatter(1,np.mean(v<=1),s=36,c=colors[j],edgecolor='white',lw=.6,zorder=5)
 ax.set(xlim=(0,max(1.5,np.quantile(d.d30/cut,.992))),ylim=(0,1.025))
 ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis='y',alpha=.25);ax.set_title(title,fontsize=16,weight='bold',pad=9)
 ax.text(.97,.06,'Type 3 above cutoff   '+f'{(d.d30[g==3]>cut).mean():.1%}',transform=ax.transAxes,ha='right',fontsize=11,color='#006c5b',weight='bold',bbox=dict(fc='white',alpha=.9,ec='none'))
 fig,axs=plt.subplots(2,2,figsize=(13.2,8.6));fig.subplots_adjust(top=.825,bottom=.07,left=.085,right=.979,wspace=.04,hspace=.075)
 fig.suptitle(title+'   ·   Training density and synthetic samples',weight='bold',size=20,y=.987)
 fig.text(.53,.916,f'Real train  n = {n:,}     /     10,000 points per panel     /     Contours enclose 50%, 80% and 95% of estimated training mass',ha='center',fontsize=11.5)
 for col,j in enumerate([1,3]):axs[0,col].set_title(['Type 1   ·   Observed','Type 3   ·   Extrapolated'][col],color=colors[j],fontsize=16,weight='bold',pad=10)
 for row,(mode,path) in enumerate([('UMAP',R.parent/'gpt1221'/m/'points.csv'),('densMAP',p/'densmap.csv')]):
  a=pd.read_csv(path);a=a[a.kind!=2].reset_index(drop=True)
  assert np.array_equal(a.kind,g) and np.array_equal(a.row_id,np.r_[np.arange(n),np.arange(10000),np.arange(20000,30000)])
  xy=a[['x','y']].values;bg=xy[:n]
  centers,gr,lv,den,bw=kde(bg,xy)
  tree=cKDTree(bg);dist=np.r_[tree.query(bg,k=[31])[0].ravel(),tree.query(xy[n:],k=[30])[0].ravel()]
  d[mode+'_r']=dist;d[mode+'_density']=den
  for j in [0,1,3]:
   ix=g==j
   rows.append(dict(dataset=title,method=mode,group=j,bandwidth=bw,out95=np.mean(den[ix]<lv[0]),sparse_2d=np.mean(dist[ix]>np.quantile(dist[:n],.95)),rank_rho=spearmanr(dist[ix],d.d30[ix]).statistic))
  for col,j in enumerate([1,3]):
   a=axs[row,col];x,y=centers
   a.contourf(x,y,gr,levels=[*lv,gr.max()+1],colors=['#eef0f3','#d7dce3','#adb8c7'])
   a.scatter(*xy[g==j].T,s=4.2 if j==1 else 6,c=colors[j],alpha=.37,lw=0,marker='o' if j==1 else '^',rasterized=True)
   a.contour(x,y,gr,levels=lv,colors=['#7a8392','#525e70','#28364a'],linewidths=[.85,.8,.8],linestyles=['--','-','-'],alpha=.92)
   a.set(xticks=[],yticks=[],xlim=(x[0],x[-1]),ylim=(y[0],y[-1]))
   a.text(.02,.96,'Outside 95%   '+f'{np.mean(den[g==j]<lv[0]):.1%}',va='top',transform=a.transAxes,fontsize=11,weight='bold',bbox=dict(facecolor='white',edgecolor='none',alpha=.92))
   if col==0:a.set_ylabel(mode,fontsize=15,labelpad=10,weight='bold')
 d.to_csv(p/'distances.csv',index=False)
 fig.text(.53,.021,'Dark gray = high training density      ·      Dashed line = 95% contour      ·      Shared coordinates within each row',ha='center',fontsize=11)
 save(fig,title+'_density')
bx[0].set_ylabel('Cumulative share',fontsize=12)
fig2.text(.52,.074,'Distance / training cutoff     ·     Above 1 = farther from the training sample than the 95th-percentile threshold',ha='center',fontsize=11.5)
fig2.text(.52,.018,'Original feature space    /    Full samples    /    Curves cropped at the upper tail for display',ha='center',size=10,color='#586877')
save(fig2,'KNN_distance')
for key,data in [('projection',rows),('by_card',detail),('knn_summary',sensitivity)]:
 df=pd.DataFrame(data);df.to_csv(R/(key+'.csv'),index=False);print(df.round(4).to_string(index=False))
