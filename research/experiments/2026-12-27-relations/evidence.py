"""Post-lock descriptive check of all screened options. No feedback into generation."""
from proposal import *
from recovery import LABELS
def run():
    out=[]
    for n,g in JOBS:
        prev={a['triple'] for a in json.loads((LAST/'plans'/f'{n}_{g}.output.json').read_text())['plans']}
        opts=json.loads(json.loads(packet(n,g,'input').read_text())['messages'][0]['content'].splitlines()[-1])['options']
        now={a['triple']:i for i,a in enumerate(proposals(n,g),1)}
        h=pd.read_pickle(SRC/n/f'hidden{g}.pkl')
        t=load(n,g)
        c=library(n,t)
        split=np.random.default_rng(1227).permutation(len(h))<len(h)//2
        for key,a in opts.items():
            hit=states(h,c,key)==7
            out.append(dict(dataset=n,fold=g,group=LABELS[n][g],triple=key,scenario=' · '.join(a['events']),
                selected=key in now,rank=now.get(key,0),previously_selected=key in prev,training=len(t),held=len(h),
                train_hits=a['observed'],expected=a['expected'],partial_ab=a['partial'][0],partial_ac=a['partial'][1],partial_bc=a['partial'][2],
                held_hits=hit.sum(),half_a=(hit&split).sum(),half_b=(hit&~split).sum()))
    p=pd.DataFrame(out)
    p.to_csv(RES/'candidates.csv',index=False)
    print(p.query('train_hits==0')[['dataset','scenario','rank','previously_selected','held_hits','half_a','half_b']].to_string(index=False))
if __name__=='__main__':run()
