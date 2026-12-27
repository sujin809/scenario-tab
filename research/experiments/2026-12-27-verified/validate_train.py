"""Only after open proposals: test possible contexts on train halves. Never access test."""
from hypotheses_first import *
from hypotheses import entropy_gap
from itertools import combinations
from propose import shift_counts
def make_contexts(n,g):
    t=clean(n,train(n,g))
    c,d=lexicon(n,t)
    defs=concepts(n,c)
    ev={k:mask(t[v[1]],v[2]).astype('int8') for k,v in c.items()}
    keys=[k for k,v in ev.items() if min(v.sum(),len(v)-v.sum())>=50]
    half=np.random.default_rng(1227).permutation(len(t))<len(t)//2
    tested={}
    for a,b,f in combinations(keys,3):
        cols={c[k][1] for k in (a,b,f)}
        if len(cols)!=3:continue
        if n=='Credit' and sum(k.startswith('BILL') for k in cols)>1:continue
        if n=='Shoppers' and not (cols&{'ProductRelated','Administrative','Informational'}):continue
        tested[(a,b,f)]=np.bincount(4*ev[a]+2*ev[b]+ev[f]+half*8,minlength=16).reshape(2,8)
    keys=list(tested)
    hist=np.stack(list(tested.values()))
    all_h=hist.sum(1)
    gap=entropy_gap(all_h)
    gap_half=entropy_gap(hist)
    ok=(gap_half.min(1)>1e-5)&(hist[:,:,[3,5,6]].min((1,2))>=5)
    rating=gap_half.min(1)/np.sqrt((1+all_h[:,7]+gap).clip(min=1))
    order=sorted(np.flatnonzero(ok),key=lambda i:(all_h[i,7]>0,-rating[i]))
    seen=set()
    out=[]
    for j,p in enumerate(answers(n,g,'propose'),1):
        anchor=p['anchor']
        x,y=p['relation'].split('/')
        extra=p['extra']
        need={d[k][1] for k in (x,y,extra)}
        assert len(need)==3
        anchors=set(defs[anchor])
        columns={c[k][1] for k in anchors}
        rel=code(t,d,p['relation'])
        summary=dict(dataset=n,fold=g,rank=j,**p,anchor_label=profile(n,t)['markers'][anchor][0],
                     x_label=d[x][0],y_label=d[y][0],z_label=d[extra][0],
                     base=delta(cells(rel)),n=len(t),triple='',scenario='',count=0,
                     tested=sum(bool(anchors.intersection(k)) for k in keys))
        for i in order:
            k=keys[i]
            if not anchors.intersection(k) or need.intersection(c[h][1] for h in k):continue
            shifts=shift_counts(k,ev) if n=='Credit' else []
            if n=='Credit' and not all_h[i,7] and sum(shifts)<5:continue
            summary['count']+=1
            if k in seen or summary['triple']:continue
            state=ev[k[0]]*4+ev[k[1]]*2+ev[k[2]]
            h=cells(rel[np.isin(state,[3,5,6])])
            if h.sum(1).min()<10 or h.sum(0).min()<5:continue
            seen.add(k)
            summary.update(triple='+'.join(k),scenario=' · '.join(c[a][0] for a in k),train_hits=int(all_h[i,7]),
                ab=int(all_h[i,6]),ac=int(all_h[i,5]),bc=int(all_h[i,3]),
                expected=float(all_h[i,7]+gap[i]),gap_first=float(gap_half[i,0]),gap_second=float(gap_half[i,1]),
                lower_support=int(hist[i,:,[6,5,3]].min()),analogues=sum(shifts) if n=='Credit' else None,
                local=delta(h),smaller=int(h.sum(1).min()),rating=float(rating[i]))
        summary['status']='통과' if summary['triple'] else '조건과 관계 열 중복' if columns and columns<=need else '근거 충분한 맥락 없음'
        out.append(summary)
    packet(n,g,'screen').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    return out

def review_request(n,g):
    rows=json.loads(packet(n,g,'screen').read_text())
    items=[]
    for p in rows:
        a={k:p[k] for k in ['situation','stakes','anchor_label','scenario','status','reason']}
        a['relation']=[p['x_label'],p['y_label'],p['direction']]
        a['independent']=[p['z_label'],p['prediction']]
        if p['triple']:a['support']=[p[k] for k in ('ab','ac','bc')]
        items.append(a)
    prompt="""Independent critical reviewer. Assess these three hypotheses in their given order. You did not generate them. Treat all text as hypotheses. Each scenario field is the train-supported refinement of ONE anchor. Other details may be unknown. support = counts satisfying exactly two conditions AB,AC,BC, not evidence for motive. Credit status and bill differ. Shoppers is one session. Adult is cross-sectional. Check whether (1) there is a plausible practical or social situation, (2) the refined context is compatible with the anchor AND story, with no contradiction or missing essential defining behavior, (3) proposed change in P(second|first)-P(second|not first) vs train and extra frequency prediction have a sensible rationale. Mark unobserved motivation as conjecture; reject an impossible story or unjustified stereotyping. Lack of direct proof alone need not fail plausibility. If no refinement, compatible=false. Give one short Korean limitation or alternative explanation each. No new rules."""
    return payload(prompt,dict(table=n,items=items),dict(plausible={'type':'boolean'},compatible={'type':'boolean'},
                   reasoned={'type':'boolean'},caution=S),'review',800)
if __name__=='__main__':
    rows=[]
    for n,g in JOBS:
        data=make_contexts(n,g)
        rows.extend(data)
        size=save(n,g,'review',review_request(n,g))
        print(n,g,size,[(r['anchor'],r.get('train_hits'),r['count']) for r in data],flush=True)
        assert size<=8800
    pd.DataFrame(rows).to_csv(RES/'screen.csv',index=False)
