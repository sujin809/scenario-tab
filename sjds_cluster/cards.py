"""Train-only candidate registry and empirical support checks."""
from groups import *
from sjds.common import column_types,Discretizer,violations
from synthesis import Dataset,Sampler,save_json
from scipy.special import xlogy

# Finite vocabulary, no target or sensitive sex/race prompts. Exact values only.
cols={
 'adult':['age','hours-per-week','marital-status','workclass','education','occupation'],
 'default':['AGE','LIMIT_BAL','EDUCATION','MARRIAGE','PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6'],
 'shoppers':['Administrative','Informational','ProductRelated','VisitorType','Month','Browser','Region','TrafficType','OperatingSystems','Weekend']}
axes={'adult':('age',1),'default':('LIMIT_BAL',10000),'shoppers':('Administrative',1)}
MIN=20
def candidates(name,t,lab):
    # score each missing triple via minimum pair support and diversity of the three contexts
    codes={}
    levels={}
    for k in cols[name]:
        codes[k],levels[k]=pd.factorize(t[k],sort=True)
        assert codes[k].min()>=0
    hist={}
    for a,b in combinations(codes,2):
        shape=(len(levels[a]),len(levels[b]),4)
        hist[a,b]=np.bincount((codes[a]*shape[1]+codes[b])*4+lab,minlength=np.prod(shape)).reshape(shape)
    records=[]
    for a,b,h in combinations(codes,3):
        if name=='shoppers' and len(set([a,b,h])&set(cols[name][:4]))<2:continue
        if name=='default' and not any(k.startswith("PAY_") for k in [a,b,h]):continue
        A,B,C=[len(levels[k]) for k in [a,b,h]]
        n=np.bincount((codes[a]*B+codes[b])*C+codes[h],minlength=A*B*C).reshape(A,B,C)
        ab,ac,bc=hist[a,b],hist[a,h],hist[b,h]
        ok=(n==0)&(ab.sum(2)[:,:,None]>=MIN)&(ac.sum(2)[:,None,:]>=MIN)&(bc.sum(2)[None,:,:]>=MIN)
        for i,j,k in zip(*np.where(ok)):
            c={a:levels[a][i],b:levels[b][j],h:levels[h][k]}
            if any(str(v) in ['?','unknown'] for v in c.values()):continue
            if c.get('workclass')=='Never-worked': continue
            if name=='adult' and c.get('age',90)<22 and c.get('education') in ['Doctorate','Prof-school','Masters']:continue
            counts=np.array([ab[i,j],ac[i,k],bc[j,k]])
            support=counts.sum(1)
            probs=counts/support[:,None]
            mix=probs.mean(0)
            js=xlogy(probs,probs).sum(1).mean()-xlogy(mix,mix).sum()
            score=np.log1p(support.min())*(1+js/np.log(3))
            records.append(dict(conditions=c,pair_n=support.tolist(),pair_clusters=counts.tolist(),joint_n=0,js=js,score=score))
    return sorted(records,key=lambda r:-r['score'])

def shortlist(records):
    out=[]
    for item in records:
        if any(list(r['conditions'])==list(item['conditions']) for r in out): continue
        out.append(item)
        if len(out)==3:break
    return out

class Training(Dataset):
    def __init__(self,name,t,meta):
        self.name=name
        self.target=meta['target']
        self.pos=sorted(t[self.target].unique())[-1]
        self.rules=meta['rules']
        self.train=t.reset_index(drop=True)
        self.disc=Discretizer(t,column_types(t))
        self.parents=json.loads(Path(__file__).with_name("parents.json").read_text())[name]
        self.axis=axes[name][0]
        v=view(name,self.train.drop(columns=self.target))
        self.space=Space(v)
        self.model=fit(self.space.encode(v),4,seed)
        self.uid=self.model.labels_
    def labels(self,z):
        return self.model.predict(self.space.encode(view(self.name,z.drop(columns=self.target))))
    def references(self,kind,u,c):
        if kind==1:
            return [np.flatnonzero(self.uid==u),np.arange(len(self.train))]
        if kind==2:return super().references(kind,u,c)
        # univariate extrapolation. Use closest upper ranks, broad and narrow.
        x=self.train[self.axis]
        return [np.flatnonzero(x>=x.quantile(q,interpolation='lower')) for q in (.95,.8)]
    def valid(self,z,kind,u,c):
        ok=~violations(z,self.rules)
        if kind==1:ok&=self.labels(z)==u
        if kind==2:
            for k,v in c.items():ok&=z[k].eq(v).values
        if kind==3:ok&=z[self.axis].between(*c[self.axis]).values
        return ok
    def outside(self):
        k,step=axes[self.name]
        b=int(self.train[k].max())
        if self.name=='adult' and b>=90:return None
        return {k:[b+step,min(b+3*step,90) if self.name=='adult' else b+3*step]}

def propose(d):
    t=d.train
    profile=describe(view(d.name,t.drop(columns=d.target)),d.uid,4)
    pool=candidates(d.name,t,d.uid)
    return dict(context=profile.to_dict('records'),n_eligible=len(pool),t2=shortlist(pool),t3=d.outside(),registry_top10=pool[:10])

if __name__=='__main__':
    name=sys.argv[1]
    meta,t=load(name)
    root=Path(sys.argv[2])/name
    y=np.load(root/'group.npy')
    for g in range(K):
        d=Training(name,t[y!=g],meta)
        reg=propose(d)
        save_json(root/f'train_{g+1}.json',reg)
        print(name,g+1,reg['n_eligible'],[r['conditions'] for r in reg['t2']],reg['t3'],flush=True)
