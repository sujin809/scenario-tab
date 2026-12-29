"""Descriptive audit of observed scenarios and the Credit example, after generation."""
from baseline import HERE, JOBS, OLD, frame, hits, fixed, ex, np, pd
from candidates import test
from specification_id import bind

def run():
    partitions=[]
    example=[]
    for n,g in JOBS:
        train=ex.fit_table((n,g,0))
        held=pd.read_pickle(fixed.DATA/n/f'hidden{g}.pkl')
        one=frame(n,g,'ordinary')
        observed,info=bind(f'{n}_{g}_0',train)
        hit,_=hits(n,g)
        groups={'train':train,'hidden':held,'type1':one,'hidden_reached':held.loc[hit]}
        for side,t in groups.items():
            a,b=[test(t,v) for v in observed]
            counts=np.bincount(2*a.astype(int)+b,minlength=4)
            assert counts.sum()==len(t)
            if side=='train':
                assert counts.min()>=20
            partitions.append(dict(dataset=n,fold=g,group=OLD.loc[n,g].group,source=side,
                a=info['event_a'],b=info['event_b'],rows=len(t),neither=counts[0],b_only=counts[1],
                a_only=counts[2],both=counts[3]))
            if n=='Credit' and g==0:
                x=t.SEX.eq('female')
                y=t.EDUCATION.eq('university')
                z=t.MARRIAGE.eq('married')
                example.append(dict(source=side,rows=len(t),female=x.sum(),university=y.sum(),
                                    married=z.sum(),female_university=(x&y).sum(),
                                    female_married=(x&z).sum(),university_married=(y&z).sum(),
                                    female_university_married=(x&y&z).sum()))
    pd.DataFrame(partitions).sort_values(['dataset','fold']).to_csv(HERE/'results/type1_cells.csv',index=False)
    pd.DataFrame(example).to_csv(HERE/'results/credit_example.csv',index=False)
    print(pd.DataFrame(example))

if __name__=='__main__':
    run()
