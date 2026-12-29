"""Check the public paired results without access to raw data or private caches."""
from pathlib import Path
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
data=here/'results'
prev=here.parent/'2026-12-29-joint-mask/results'
keys=['dataset','fold']
def table(name):
    return pd.read_csv(data/(name+'.csv'))


b=table('benchmark').sort_values(['dataset','method'])
ref=pd.read_csv(here.parent/'2026-12-28-observed/results/benchmark.csv').sort_values(['dataset','method'])
assert len(b)==12 and b.method.eq('Ours').sum()==3
pd.testing.assert_frame_equal(b.drop(columns='source'),ref.drop(columns='source'),check_exact=False,rtol=1e-7)
p,m=table('plans'),table('match')
s=table('comparison').set_index(keys).sort_index()
a=table('summary').set_index('dataset').sort_index()
prior=pd.read_csv(prev/'scores.csv').set_index(keys).sort_index()
assert len(s)==15 and s.index.equals(prior.index)
for col in ['one_hit','held','trait']:
    assert s[col].equals(prior[col])
for col,old in [('previous_hit','two_hit'),('previous_only','only'),('previous_direct','direct')]:
    assert s[col].equals(prior[old])
assert (s.two_hit==s.previous_hit+s.gain-s.loss).all()
assert (s.two_hit==s['only']+s.both).all()
assert (s.direct_only<=s['only']).all() and (s.direct<=s.matched).all() and (s.direct<=s.two_hit).all()
assert s.held.sum()==91172 and s.two_hit.sum()==8511 and s['only'].sum()==4309
assert s.direct.sum()==490 and s.direct_only.sum()==331
assert s.both_better.sum()==2 and s.recovery_up.sum()==6
assert (s.both_better&(s['sparse']>=s.previous_sparse)).sum()==1
assert s.groupby('dataset').held.sum().to_dict()=={'Adult':48842,'Credit':30000,'Shoppers':12330}
for col in ['two_hit','previous_hit','only','previous_only','held','matched','direct','eligible']:
    assert a[col].equals(s.groupby('dataset')[col].sum())
for col in ['mixing','sparse','joint_mixing','previous_mixing','previous_sparse','previous_joint_mixing','tvd']:
    np.testing.assert_allclose(a[col],s.groupby('dataset')[col].mean())
np.testing.assert_allclose(a.coverage,a.two_hit/a.held)
assert len(p)==len(m)==90 and p.groupby(keys).generated.sum().eq(30000).all()
assert p.groupby(keys).triple.nunique().eq(6).all()
assert p[['copies','train_hits','invalid']].eq(0).all().all()
assert p.structural.all() and p.independent.all() and p.training.eq('방향 일치').all()
assert p.decision.eq('보류').all()
assert p.support.min()>=10 and p.calibrated.sum()==215
assert p.generated.sum()==450000 and p.source.eq('이번 제안').sum()==37
assert len(table('pilot'))==108 and table('pilot').selected.sum()==90
assert m.groupby(keys).eligible.sum().equals(s.eligible)
k=keys+['condition']
j=p.merge(m,on=k+['generated'],validate='1:1')
j=j.merge(table('distribution').query('stage=="coherence"'),on=k+['hidden_matches'],validate='1:1')
assert len(j)==90 and (j.hidden_matches>0).sum()==35 and (j.type1_matches>0).sum()==73
assert len(j.query('hidden_matches>0 and type1_matches==0'))==5
assert j.relation_signed.count()==4
assert len(j.query('relation_signed>0 and extra_signed>0'))==3
assert len(j.query('relation_matches==3 and extra_matches==3'))==58
assert table('coherence').groupby('stage').both.sum().to_dict()=={'coherence':58,'previous':28}
assert len(table('sensitivity'))==120
fix=table('fixed_conditions')
assert len(fix)==39 and fix.held.sum()==11014 and fix.two_hit.sum()==10767
print('Verified the Type 1 benchmark, 39 fixed conditions, 15 masks and 90 Type 2 specifications.')
