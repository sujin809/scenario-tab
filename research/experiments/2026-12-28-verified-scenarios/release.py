"""Export only verified draws to a new private directory. Never consult benchmark outcomes."""
import tempfile
from frames import RUN, R, SEEDS, pd, Path, inputs
from audit import jobs
from verification import verify

def release():
    dest=Path(tempfile.mkdtemp(prefix='passed_',dir=RUN))
    inventory=[]
    for key,ready in jobs():
        if not ready.exists():
            raise RuntimeError('Missing samples')
        side,n,g,j=key
        args=inputs(*key)
        rec,logs=verify(n,*args)
        accepted=rec['decision']=='통과'
        count=0
        if accepted:
            for seed,df in zip(SEEDS,args[2],strict=True):
                df.to_pickle(dest/f'{side}_{n}_{g}_{j}_{seed}.pkl')
                count+=len(df)
        inventory.append(dict(branch=side,dataset=n,fold=g,rank=j,condition=rec['condition'],
                        decision=rec['decision'],generated=sum(a['generated'] for a in logs),released=count))
    report=pd.DataFrame(inventory).sort_values(['branch','dataset','fold','rank'])
    pd.testing.assert_frame_equal(report.drop(columns=['generated','released']).reset_index(drop=True),
        pd.read_csv(R/'verification.csv')[list(report.columns[:-2])])
    report.to_csv(R/'release.csv',index=False)
    report.to_csv(dest/'manifest.csv',index=False)
    print(dest)
if __name__=='__main__':release()
