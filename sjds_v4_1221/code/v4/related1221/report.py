from pathlib import Path
import pandas as pd
R=Path(__file__).parent
d=pd.concat([pd.read_csv(f) for f in sorted(R.glob('*_12??_?.csv'))],ignore_index=True)
assert len(d)==360 and d.auc.between(0,1).all()
idx=['kind','dataset','scope','seed','task','threshold','n','positive']
p=d.pivot(index=idx,columns='method',values='auc').reset_index()
p['teacher']=d[d.method=='Raw'].set_index(idx).sort_index().teacher_auc.values
assert len(p)==90 and p.notna().all().all()
for m in ['S8_soft','S8_direct','Replay','teacher']:
 p[m+'_delta']=p[m]-p.Raw
p['soft_vs_replay']=p.S8_soft-p.Replay
p.to_csv(R/'per_seed.csv',index=False)
g=p.groupby(['scope','kind','dataset'])
r=g[['Raw','S8_soft','S8_direct','Replay','teacher','S8_soft_delta','S8_direct_delta','soft_vs_replay']].mean()
for m in ['S8_soft_delta','S8_direct_delta','soft_vs_replay']:
 r[m+'_wins']=g[m].apply(lambda a:(a>0).sum())
 r[m+'_sd']=g[m].std()
r.to_csv(R/'summary.csv')
print(r.iloc[:,:9].round(5).to_string())
print(p[p.scope=='OOD'].groupby(['kind','dataset']).agg({'n':['min','max'],'positive':['min','max'],'threshold':['min','max']}))
