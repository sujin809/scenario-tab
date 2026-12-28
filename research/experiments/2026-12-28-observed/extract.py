"""Extract trusted benchmark tables in the original benchmark environment."""
import os
from pathlib import Path
from synthesis import Dataset,title

if __name__=='__main__':
    root=Path(os.environ['NEXT'])
    for ident,n in title.items():
        d=Dataset(ident)
        d.train.to_pickle(root/'train'/f'{n}_bench.pkl')
        d.test.to_pickle(root/'bench'/f'{n}_test.pkl')
        print(n,len(d.train),len(d.test),list(d.train))
