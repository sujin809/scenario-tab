"""Exploratory follow-up on Credit only. Train-context conditions are virtual events.
The original Adaptive DAG proposes rows using three pair references. Score their
derived events after a complete row exists. Stop at a fixed proposal budget.
"""
from context_check import discrete
from cards import *
from sklearn.metrics import normalized_mutual_info_score
from measure import cKDTree
import cards

POOL=12000
BUDGET=1200
class Pairs:
    references_relaxed=Dataset.references_relaxed
    def __init__(self,bins): self.train=bins
class CreditContext(Training):
    def __init__(self,tr,m):
        super().__init__('default',tr,m)
        fields=view('default',self.train)
        bins,_,self.cuts=discrete(fields,fields)
        self.bin=bins
        self.refs=Pairs(bins)
    def references(self,kind,u,c):
        return self.refs.references_relaxed(c)
    def folds(self,kind,c,refs):
        return Dataset.folds(self.refs,kind,c,refs)
    def valid(self,z,kind,u,c):
        # First stage checks raw schema only. Conditions on derived variables are enforced below.
        return ~violations(z,self.rules)
    def events(self,x):
        b=view('default',x)
        for k,bounds in self.cuts.items():
            b[k]=np.where(b[k].between(bounds[0],bounds[-1]),
                          np.searchsorted(bounds[1:-1],b[k]),-1)
        return b
def matches(x,c):
    return x[list(c)].eq(pd.Series(c)).all(axis=1).to_numpy()

def propose_credit(tr,meta,folder):
    d=CreditContext(tr,meta)
    cards.cols['context']=list(d.bin.columns)
    choice=shortlist(candidates('context',d.bin,d.uid))
    assert len(choice)==3
    sampler=Sampler(d)
    z=d.disc(d.train)
    assert set(d.bin).isdisjoint(d.train)
    for k in d.parents:
        for h in d.bin:
            sampler.mi[k,h]=normalized_mutual_info_score(z[k],d.bin[h])
    res=[]; logs=[]
    for j,card in enumerate(choice,1):
        c=card['conditions']
        assert not matches(d.bin,c).any()
        assert [len(r) for r in d.references(2,j,c)]==card['pair_n']
        pool,log=sampler.sample(2,j,POOL,c)
        valid=pool.loc[matches(d.events(pool),c)]
        log.update(accepted=len(valid))
        res.append(valid)
        logs.append(log)
    union=pd.concat(res,ignore_index=True)
    row=union.sample(min(BUDGET,len(union)),replace=False,random_state=seed)
    for j,card in enumerate(choice,1):
        logs[j-1]['final_n']=int((row.uid==j).sum())
        assert matches(d.events(row[row.uid==j]),card['conditions']).all()
    row.to_csv(folder/'credit_context.csv',index=False)
    save_json(folder/'credit_context_log.json',dict(cards=logs,cuts=d.cuts))
    print(folder.name,[len(x) for x in res],len(row),flush=True)

def run(root,fold):
    meta,t=load('default')
    lab=np.load(root/'group.npy')
    folder=root/f'C{fold}'
    tr=t[lab!=fold-1].reset_index(drop=True)
    propose_credit(tr,meta,folder)
if __name__=='__main__':
    run(Path(sys.argv[1])/'default',int(sys.argv[2]))
