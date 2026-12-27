"""Descriptive interpretation checks. Neither the predictions nor generation use hidden counts."""
from hypotheses_first import *
notes={
'Adult':[
'탄력근무 선택·양육 부담은 측정되지 않는다','취업 준비·학력 차별은 확인할 수 없다','이혼 고민·경제적 자립 여부가 없다',
'돌봄 부담은 확인할 수 없다','','고용 불안정 여부는 없다',
'육아·경력단절을 확인할 수 없다','','',
'주당 근무시간은 추가 점검한다. 소득 변동은 확인할 수 없다','돌봄과 근로시간 변화는 알 수 없다','',
'비정규직 여부와 복지 접근을 확인할 수 없다','중년 여부는 추가 점검한다. 가족 지원 변화는 알 수 없다','건강과 고령 여부를 조건이 보장하지 않는다'],
'Credit':[
'고령 여부는 추가 점검한다. 납부를 잊었다는 해석은 검증할 수 없다','프리랜서·소득 변동은 표에 없다','한도로 실제 고액 소비와 납부 지연을 확인할 수 없다',
'연체 이력이 필수 조건에 없다','소비 급변을 직접 확인하지 않았다','다른 결제수단은 관측되지 않는다',
'이월 기록 자체는 연체 기록을 뜻하지 않는다','한도 초과는 추가 점검한다. 자동결제 실패·청구 오류는 확인할 수 없다','8월 청구 급증은 추가 점검한다. 사유는 알 수 없다',
'지속적인 소액 결제를 보장하지 않는다','청구액 변동 폭을 지정하지 않았다','기간 내내 미사용이라는 설명에 8월 이월이 포함됐다',
'높은 한도는 조건에 없다','높은 청구액과 낮은 납부액을 지정하지 않았다','장기간 미사용을 보장하지 않는다'],
'Shoppers':[
'재방문과 정보 활용을 모두 보장하지 않는다','다수 열람을 지정하지 않았다','혜택 상실은 표에 없다',
'구매 결정 시점을 알 수 없다','재방문자의 계절별 변화는 확인할 수 없다','정보 페이지 활용을 지정하지 않았다',
'신규 방문을 지정하지 않았다','재방문과 계정 페이지 열람이 모두 요구되지 않는다','상품 다수 열람을 요구하지 않는다',
'정보 페이지와 계정 페이지는 별개다','신규 방문과 계정 미방문을 보장하지 않는다','즉흥 구매 여부를 알 수 없다',
'정보 페이지 미방문이라는 설명과 방문 조건이 충돌한다','체류 시간과 이탈률은 추가 점검한다. 페이지별 이탈 사유는 모른다','상품 소수 열람·즉시 이탈은 보장되지 않는다']}
def detail(n,g,j,t):
    if n=='Adult':
        if (g,j)==(3,1):return '주당 근무 40시간 이하',lambda f:f['hours-per-week']<=40
        if (g,j)==(4,2):return '나이 40~59세',lambda f:f.age.between(40,59)
    if n=='Credit':
        if (g,j)==(0,1):return '65세 이상',lambda f:f.AGE>=65
        if (g,j)==(2,2):return '4~8월 중 청구액이 한도를 한 번 이상 초과',lambda f:f[[f'BILL_AMT{k}' for k in range(2,7)]].max(axis=1)>f.LIMIT_BAL
        if (g,j)==(2,3):
            z=t.BILL_AMT2-t.BILL_AMT3
            threshold=z[z>0].quantile(.75)
            return f'7→8월 청구 증가액 {threshold:,.2f} 초과',lambda f:(f.BILL_AMT2-f.BILL_AMT3)>threshold
    if n=='Shoppers' and (g,j)==(4,2):
        q=t.Administrative_Duration
        threshold=q[q>0].quantile(.75)
        return f'계정 체류 {threshold:.2f} 초과 및 이탈률 양수',lambda f:(f.Administrative_Duration>threshold)&(f.BounceRates>0)
    return '직접 확인 불가',None

def audit():
    case=pd.read_csv(RES/'cases.csv')
    out=[];extra=[]
    for n,g in JOBS:
        folder=OUT/n/f'fold{g}'
        t=train(n,g)
        h=pd.read_pickle(SRC/n/f'hidden{g}.pkl')
        c,d=lexicon(n,t)
        for a in case[(case.dataset==n)&(case.fold==g)].itertuples():
            j=a.rank
            note=notes[n][3*g+j-1] if a.allocation else a.omit
            key=dict(dataset=n,fold=g,rank=j,group=a.group,scenario=a.scenario,discrepancy=note)
            if not a.allocation:
                out.append(key)
                continue
            q=h[states(h,c,a.triple)==7]
            assert len(q)==a.held_hits and (states(t,c,a.triple)==7).sum()==a.train_hits
            ref=pd.read_pickle(folder/f'matches{j}.pkl')
            syn=pd.concat([pd.read_pickle(folder/f'{s}_part{j}.pkl') for s in SEEDS],ignore_index=True)
            assert len(syn)==3*a.allocation
            xr=code(ref,d,a.relation)
            xs=code(syn,d,a.relation)
            counts=cells(xr).flatten()
            weights=cells(xs).flatten()/len(syn)
            _,col,cut=d[a.z]
            success=np.bincount(xr,weights=mask(ref[col],cut).astype(int),minlength=4)
            ok=counts[weights>0].min()>0
            balanced=weights@(success/np.maximum(counts,1)) if ok else np.nan
            b=cells(code(q,d,a.relation))
            hit=(a.held_D-a.base)*(1 if a.direction=='higher' else -1)>0 if b.sum(1).min()>=10 else np.nan
            out.append(dict(**key,held_min=b.sum(1).min(),direction_hit=hit,balanced=balanced,
                    min_control=int(counts[weights>0].min()),matched_error=abs(a.held_rate-a.matched_rate),
                    balanced_error=abs(a.held_rate-balanced),generated_error=abs(a.held_rate-a.generated_rate)))
            if a.train_hits==0:
                label,check=detail(n,g,j,t)
                def total(f):return int(check(f).sum()) if check else np.nan
                extra.append(dict(**key,situation=a.situation,anchor_label=a.anchor_label,held_hits=len(q),
                     reference_hits=len(ref),generated=len(syn),additional=label,strict_held=total(q),
                     strict_ref=total(ref),strict_generated=total(syn),correct=a.correct))
    pd.DataFrame(out).to_csv(RES/'wording.csv',index=False)
    pd.DataFrame(extra).to_csv(RES/'observable.csv',index=False)

def summarize():
    def read(k):return pd.read_csv(RES/(k+'.csv'))
    keys=['dataset','fold','rank']
    case=read('cases').merge(read('wording').drop(columns=['group','scenario']),on=keys,validate='one_to_one')
    eq=read('equal').merge(case[keys+['train_hits']],on=keys)
    score=read('primary')
    util=read('utility_primary').query("scope=='집단별'")
    out=[]
    strata=[]
    for n in [*NAMES,'전체']:
        def sub(d):return d if n=='전체' else d[d.dataset==n]
        a,m,u,q,e,v=map(sub,[case,score,util,read('duplicates'),eq,read('unseen')])
        ok=a.allocation>0
        missing=a.train_hits.eq(0)
        found=a.held_hits.gt(0)
        row=dict(dataset=n,proposals=len(a),accepted=ok.sum(),accepted_absent=(ok&missing).sum(),
                 accepted_confirmed=(ok&missing&found).sum(),seen_confirmed=(ok&~missing&found).sum(),
                 wins=u.won.sum(),positive_add=u.add_max.gt(0).sum(),gain_vs_basic=(m.ours_coverage>m.basic_coverage).sum(),
                 gain_vs_matched=(m.ours_coverage>m.matched_coverage).sum())
        for k in ['full_match','train_match','hidden_match','input_match','n','repeat']:row[k]=q[k].sum()
        for k in ['real_hits','repeat_hits','basic_hits','matched_hits','hits']:row[k]=u[k].mean()
        for arm in ['basic','matched','ours']:
            for k in ['coverage','precision','pair','unique']:
                col=arm+'_'+k
                row[col]=m[col].mean()
            if arm!='basic':row[arm+'_unseen_coverage']=v[v.arm==arm].coverage.mean()
        out.append(row)
        for label,absent in [('학습 미관측',True),('학습 관측',False),('모두',None)]:
            s=a[ok] if absent is None else a[ok&(missing==absent)]
            y=e if absent is None else e[e.train_hits.eq(0)==absent]
            f=s[s.correct.notna()]
            z=f[f.balanced_error.notna()]
            rec=dict(dataset=n,subset=label,total=len(s),confirmed=s.held_hits.gt(0).sum(),
                controls=s.reference_hits.gt(0).sum(),judged=len(f),correct=f.correct.eq(True).sum(),
                model_judged=s.direction_hit.count(),model_correct=s.direction_hit.eq(True).sum(),
                balanced_n=len(z),balanced_error=z.balanced_error.mean(),generated_error=z.generated_error.mean(),
                matched_error=z.matched_error.mean(),better=(z.generated_error<z.balanced_error).sum())
            for arm in ['matched','ours']:
                for k in ['equal_pair','equal_coverage']:rec[arm+'_'+k]=y[y.arm==arm][k].mean()
            strata.append(rec)
    pd.DataFrame(out).to_csv(RES/'summary.csv',index=False)
    pd.DataFrame(strata).to_csv(RES/'strata.csv',index=False)
    print(pd.DataFrame(out).set_index('dataset').T.round(5))
    print(pd.DataFrame(strata).tail(3).round(5).to_string(index=False))
if __name__=='__main__':audit();summarize()
