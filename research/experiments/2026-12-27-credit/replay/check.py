from summary import *
from population import table
def main():
    true=table();y=np.load('hidden/cluster.npy')
    assert len(y)==len(true)==30000 and len(comb)==50
    assert len(cov)==120 and len(adher)==len(runs[runs.arm.isin(ranks)])==75
    assert len(set(comb[comb.arm.isin(ranks)].label))==16
    charges=0
    for j in range(5):
        tr=pd.read_pickle(f'train/{j}.pkl')
        te=pd.read_pickle(f'hidden/{j}.pkl')
        pd.testing.assert_frame_equal(tr,true[y!=j].reset_index(drop=True))
        pd.testing.assert_frame_equal(te,true[y==j].reset_index(drop=True))
        inp=json.loads(Path(f'plans/{j}_input.json').read_text())
        out=json.loads(Path(f'plans/{j}_output.json').read_text())
        charges+=out['usage']['cost']
        assert inp==payload(profile(keepcols(tr)))
        assert len(inp['messages'])==1
        p=json.loads(inp['messages'][0]['content'].split('TRAINING PROFILE\n')[-1])
        assert p['rows']==len(tr)
        for s in cfg['seeds']:
            ids=np.load(f'saved/draw{j}_{s}.npz')
            pool=pd.read_pickle(f'pools/{j}_{s}.pkl')
            z=measurements(pool); keys=np.load(f'pools/{j}_{s}.npz')
            assert len(pool)==50000
            for arm,pp in zip(ranks,read_designs(j)):
                sc,match=stats(pp,z)
                ok=np.argsort(keys['key']/(keys['w']*16**sc))[:10000]
                assert np.array_equal(ok,ids[arm])
                q=pd.read_csv(f'gen/{j}_{s}_{arm}.csv')
                pd.testing.assert_frame_equal(pool.iloc[ok].reset_index(drop=True),q,check_dtype=False)
            batch=runs[(runs.group==j)&(runs.seed==s)]
            assert batch.matched.nunique()==1 and batch.matched.min()==batch.usable.min()
    assert charges<.10
    print('verified',len(cov),'synthetic tables, 75 scenario draws, 5 inputs & splits, billed',charges)
if __name__=='__main__':main()
