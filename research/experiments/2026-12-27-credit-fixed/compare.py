"""Paired customer bootstrap of fixed 3-model ensembles (no retraining)."""
from method import *
def bootstrap(g,B=2000):
    z=np.load(f'hidden/probs{g}.npz')
    y=z['truth']
    n=len(y);k=n//10
    rng=np.random.default_rng(1227+g)
    arms=['real','resample','type1','type2']
    data={}
    for a in arms:
        p=z[a]
        idx=np.argsort(-p,kind='stable')
        starts=np.r_[0,np.where(np.diff(p[idx])!=0)[0]+1]
        data[a]=(idx,starts,y[idx])
    scores={a:[] for a in arms}
    for i in range(0,B,40):
        cnt=rng.multinomial(n,np.full(n,1/n),size=min(B-i,40))
        for a in arms:
            order,starts,truth=data[a]
            w=cnt[:,order]
            pos=np.add.reduceat(w*truth,starts,axis=1)
            neg=np.add.reduceat(w*(1-truth),starts,axis=1)
            area=((np.cumsum(pos,axis=1)-.5*pos)*neg).sum(1)/(pos.sum(1)*neg.sum(1))
            hit=(np.diff(np.minimum(k,w.cumsum(axis=1)),axis=1,prepend=0)*truth).sum(1)
            scores[a].append(np.c_[area,hit])
    scores={a:np.vstack(q) for a,q in scores.items()}
    records=[]
    for a,b in [('type1','real'),('type2','real'),('type2','type1')]:
        for col,name in enumerate(['auc','found']):
            diff=(scores[a]-scores[b])[:,col]
            records.append(dict(group=g,model=a,reference=b,metric=name,low=np.quantile(diff,.025),high=np.quantile(diff,.975)))
    return records
if __name__=='__main__':
    g=int(np.random.default_rng(cfg['primary_split_seed']).integers(5))
    pd.DataFrame(bootstrap(g)).to_csv('audit/bootstrap.csv',index=False)
