from sample_multi import *
import os
F=Path(os.environ['F'])
def load(name):return pd.read_csv('audit/'+name+'.csv')
perf=load('perf'); cov=load('coverage'); adher=load('adherence'); iso=load('isolate'); runs=load('run')
pos=['가운데','아래쪽','오른쪽','위쪽','왼쪽']
tasks_k=['전액 납부 후 이월·연체','한도 도달','양수 청구로 전환','이월 후 연체','이월 후 연체 (참고)']
names={'real':'실제 고객만','repeat':'실측 재추출 추가','type1':'기존 분포 재현 (Type 1)','fixed':'기존 고사용률·일부 납부 시나리오','blend':'제안 5개의 가중치 평균'}
def fmt(p):
    return ' · '.join([states[p['state']],levels[p['band']],moves[p['transition']]])
def label(g,a):
    if a in names:return names[a]
    return fmt(read_designs(g)[ranks.index(a)])
idx=['group','arm']
avg=cov.groupby(idx)[['held','inside','covered','strict_near','strict_cover','strict_base','strict_both','real_match','strict_both_base','gain','lost','eligible_hit','positive_hit']].mean()
comb=perf.join(avg,on=idx).join(adher.groupby(idx)[['selected_match','train_match','base_match','training','shared']].mean(),on=idx).join(iso.set_index(idx),on=idx)
comb['label']=[label(g,a) for g,a in zip(comb.group,comb.arm)]
comb['position']=comb.group.map(dict(enumerate(pos)))
comb['event']=comb.group.map(dict(enumerate(tasks_k)))
comb['fraction']=comb.covered/comb.held
def row(g,arm):
    return comb[(comb.group==g)&(comb.arm==arm)].iloc[0]
def props(g):return comb[(comb.group==g)&comb.arm.isin(ranks)]
def best(g):return props(g).sort_values('covered',ascending=False).iloc[0]
if __name__=='__main__':
    print(comb[(comb.arm!='repeat')][['group','arm','covered','strict_cover','top100','real_lo','real_hi','full_top100','low_n','fit_hits','reference_hits']].round(0).to_string(index=False))
    print(runs.groupby('group').matched.agg(['min','max']))
    print('n',comb[comb.arm.isin(ranks)].label.nunique())
    print('top')
    for g in [1,3,0,2,4]:
        print(g,best(g).label,props(g)[props(g).top100==props(g).top100.max()].label.tolist())
    comb.to_csv('audit/comparison.csv',index=False)
