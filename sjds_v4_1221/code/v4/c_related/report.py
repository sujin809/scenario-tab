from pathlib import Path
import pandas as pd,numpy as np
R=Path(__file__).parent
d=pd.concat([pd.read_csv(f) for f in sorted(R.glob('*_12??_?.csv'))],ignore_index=True)
assert len(d)==180 and d.auc.between(0,1).all()
idx=['kind','dataset','scope','seed','task','threshold','n','positive']
a=d.pivot(index=idx,columns='method',values='auc').reset_index()
b=pd.read_csv(R.parent/'related1221'/'per_seed.csv')
p=a.merge(b,on=idx,validate='1:1')
assert len(p)==90 and p.notna().all().all()
assert np.allclose(d.merge(b,on=idx).teacher_auc,d.merge(b,on=idx).teacher,atol=1e-12,rtol=0)
for q in ['soft','direct']:
 for method in ['Raw','S8_'+q,'Replay']:
  p[q+'_vs_'+method]=p['C_'+q]-p[method]
p.to_csv(R/'paired.csv',index=False)
g=p.groupby(['scope','kind','dataset'])
r=g[['Raw','S8_soft','C_soft','soft_vs_Raw','soft_vs_S8_soft','Replay','teacher','S8_direct','C_direct','direct_vs_S8_direct']].mean()
for m in ['soft_vs_Raw','soft_vs_S8_soft','direct_vs_S8_direct','soft_vs_Replay']:
 r[m+'_wins']=g[m].apply(lambda a:(a>0).sum())
 r[m+'_sd']=g[m].std()
r.to_csv(R/'summary.csv')
print(r.iloc[:,:10].round(5).to_string())
