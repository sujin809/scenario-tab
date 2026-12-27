"""Rebuild all held-out masks; match the saved input tables exactly before auditing projections."""
from geometry import *
out=Path(os.environ['F'])
labels=['한도 25만 · 사용률 31%','양수 청구 3개월 · 사용률 0.08%','전액 납부 4개월 · 사용률 2.6%','나이 43세 · 사용률 72%','나이 26세 · 사용률 69%']
order=[4,3,0,1,2]
if __name__=='__main__':
    t,space,z,k,y=load_real()
    # Retain original IDs in memory for the audit only, never in the output or generator.
    ids=pd.read_excel(os.environ['D'],engine='calamine',header=1,usecols=['ID'])['ID'].values
    assert len(ids)==len(t)==len(np.unique(ids))==30000
    old=pd.read_csv('audit/geometry.csv')
    results=[]; checks=[]; details=[]; foldnames=[];assignment=[]
    seen=np.zeros(len(t),int)
    for j in order:
        train=np.flatnonzero(y!=j); hidden=np.flatnonzero(y==j)
        seen[hidden]+=1
        tr=pd.read_pickle(f'train/{j}.pkl');te=pd.read_pickle(f'hidden/{j}.pkl')
        pd.testing.assert_frame_equal(tr,t.iloc[train].reset_index(drop=True),check_exact=True)
        pd.testing.assert_frame_equal(te,t.iloc[hidden].reset_index(drop=True),check_exact=True)
        both=len(np.intersect1d(ids[train],ids[hidden]))
        assert len(tr)+len(te)==len(t) and both==0
        assert set(y[train])==set(range(5))-{j} and set(y[hidden])=={j}
        cnt=np.bincount(y[train],minlength=5)
        assert cnt[j]==0
        coverage=[]; gains=[]
        for s in cfg['seeds']:
            log=json.loads(Path(f'audit/dag{j}_{s}.json').read_text())
            assert np.isclose(log['threshold'],threshold(tr))
            assert np.isclose(log['mean_score_train'],transitions(tr,threshold(tr)).mean())
            hit=[]
            for arm,a in enumerate(load_synthetic(j,s,t),1):
                assert len(a)==cfg['budget']==10000
                x=embed(space,a)
                pred=k.predict(x)
                m,cover=measure(z[hidden],x,pred==j)
                prev=old[(old.group==j)&(old.seed==s)&(old.arm=='type'+str(arm))].iloc[0]
                assert prev.covered==m['covered'] and prev.inside==m['inside']
                details.append([labels[j],s,'Type '+str(arm),len(a),m['inside'],len(hidden),m['covered'],round(m['coverage']*100,4)])
                hit.append(cover)
                assignment.append([labels[j],s,'Type '+str(arm)]+np.bincount(pred,minlength=5)[order].tolist())
                if s==101:
                    np.savez(f'scores/fold{j}_type{arm}.npz',hit=cover,inside=pred==j)
            coverage.append([h.mean() for h in hit]);gains.append([(hit[0]&~hit[1]).sum(),(hit[1]&~hit[0]).sum()])
        c=np.mean(coverage,axis=0)*100
        results.append([labels[j],*cnt[order].tolist(),len(train),len(hidden),both,round(c[0],4),round(c[1],4),round(c[1]-c[0],4)])
        print(labels[j], 'train counts',cnt[order], 'train',len(train), 'test',len(hidden),'shared ids',both,'avg%',c,'gain counts',gains,flush=True)
    assert np.all(seen==1)
    pd.DataFrame(results,columns=['가린 집단']+['학습 인원 / '+labels[i] for i in order]+['학습 합계','평가 합계','겹치는 고객 ID','Type 1 커버리지 (%)','Type 2 커버리지 (%)','차이 (%p)']).to_csv(out/'Credit_Cluster_Splits.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(details,columns=['가린 집단','시드','생성 방식','합성 행 수','가린 집단에 배정된 합성 행 수','가린 고객 수','커버한 고객 수','커버리지 (%)']).to_csv('scores/all_coverage.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(assignment,columns=['가린 집단','시드','생성 방식']+[labels[i] for i in order]).to_csv('scores/group_counts.csv',index=False,encoding='utf-8-sig')
    print('checked all 30,000 IDs, five train/test pairs and 30 synthetic tables',flush=True)
