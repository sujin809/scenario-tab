"""Refresh only the original Ours benchmark and assert Type 1 map identity."""
from baseline import run,Path,pd,np,os
if __name__=='__main__':
    root=Path(__file__).resolve().parent
    older=pd.read_csv(root.parent/'2026-12-27-open/results/benchmark.csv')
    ours=pd.DataFrame([run(i) for i in ('shoppers','adult','default')])
    for n in ours.dataset:
        for k in ['type1','real']:
            a,b=[np.load(Path(os.environ[e])/n/'standard_map.npz')[k] for e in ('PRIOR','OUT')]
            np.testing.assert_array_equal(a,b)
    pd.concat([older[older.method!='Ours'],ours],ignore_index=True).sort_values('dataset',kind='stable').to_csv(root/'results/benchmark.csv',index=False)
