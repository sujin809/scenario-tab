"""Scenario vocabulary and aggregate prompt. Reads only April--August history."""
import json, numpy as np, pandas as pd
from pathlib import Path
from population import behavior
states={'idle':'미사용 표시','full':'전액 납부 표시','roll':'이월 표시','late':'연체 표시','current':'연체 표시 없음','idle_or_full':'미사용 또는 전액 납부'}
levels={'none':'청구액 0 이하','low':'0% 초과 20% 미만 사용','mid':'20~60% 미만 사용','high':'60% 이상 사용','edge':'90% 이상 사용','active':'양수 청구'}
moves={'partial':'전월 청구액 일부 납부','cover':'전월 청구액 이상 납부','zero_pay':'납부액 0','rise':'사용률 5%p 이상 증가','fall':'사용률 5%p 이상 감소','steady':'사용률 변동 5%p 미만','switch':'납부 상태 변경','stay':'납부 상태 유지','positive_pay':'납부액 양수'}
def keepcols(t):
    return t[['LIMIT_BAL']+[prefix+str(i) for i in range(6,1,-1) for prefix in ['PAY_','BILL_AMT','PAY_AMT']]]
def measurements(t):
    x=behavior(keepcols(t))
    a=x.filter(like='state').values
    b=x.filter(like='balance').values
    p=x.filter(like='paid').values[:,1:]
    prev=b[:,:-1]; db=np.diff(b,axis=1);st=np.minimum(a,1)
    sm=dict(idle=a==-2,full=a==-1,roll=a==0,late=a>0,current=a<=0,idle_or_full=a<0)
    bm=dict(none=b<=0,low=(b>0)&(b<.2),mid=(b>=.2)&(b<.6),high=b>=.6,edge=b>=.9,active=b>0)
    change=st[:,1:]!=st[:,:-1]
    dm=dict(partial=(p>0)&(p<prev),cover=(prev>0)&(p>=prev),zero_pay=p==0,rise=db>=.05,fall=db<=-.05,
            steady=np.abs(db)<.05,switch=change,stay=~change,positive_pay=p>0)
    assert list(sm)==list(states) and list(bm)==list(levels) and list(dm)==list(moves)
    return sm,bm,dm
def profile(t):
    sm,bm,dm=measurements(t)
    def pc(a):return round(float(a.mean())*100,2)
    def cross(left,right):
        return {k:{l:pc(r[a]) for l,r in right.items()} for k,a in left.items()}
    def history(q,m):
        return {k:[pc(x),pc(x.sum(1)>=m),pc(x.all(1))] for k,x in q.items()}
    return {'rows':len(t),'monthly_state':history(sm,3),'bill_over_limit':history(bm,3),'monthly_transition':history(dm,2),
       'bill_given_state':cross({k:sm[k] for k in list(sm)[:4]},bm),
       'transition_given_prior_state':cross({k:sm[k][:,:-1] for k in list(sm)[:4]},dm),
       'next_state_given_state':cross({k:sm[k][:,:-1] for k in list(sm)[:4]},{k:sm[k][:,1:] for k in list(sm)[:4]})}
def prompt(p):
    return """You are a tabular scenario designer. This is the only training profile you may use. Propose 5 different plausible underrepresented customer trajectories based on the observed conditional relationships across April-August. Explore missing populations, not simply prevailing patterns. No source records or other runs are available. You cannot know what population is missing. Do not fabricate facts.
Each hypothesis increases the frequency of exactly ONE state, ONE bill-to-limit band and ONE transition listed below. They are soft frequency preferences over five months or four transitions. They need not hold in every month. Use at least three distinct states, three distinct bands and three distinct transitions across the 5 hypotheses. No duplicate triple. Choose compatible combinations. Avoid impossible combinations, e.g. positive payments with no activity for the whole period. Don't assume household circumstances, new variables, causation, or future outcomes.
State: idle=no consumption code, full=paid-in-full code, roll=revolving, late=any delay, current=no delay code, idle_or_full=either. Band: none=nonpositive bill, low=(0%,20%), mid=[20%,60%), high=>=60%, edge=>=90%, active=positive. Transitions: partial=positive payment less than preceding bill, cover=pay at least previous positive bill, zero_pay=no payment, positive_pay=any positive payment, rise/fall=utilization changes >=5 percentage points, steady=change <5 points in absolute value, switch/stay=change/persistence of state (four basic states).
Statistics in percent. Each triple below represents [share of months (or transitions), share of clients with this in >=3 months (or >=2 transitions), share in all]. Conditional tables give percentages among matching months.
Return exactly five ranked proposals, strongest plausible missing group first. Ground each in one relevant numeric statistic from this profile. Name the hypothesis and briefly explain why the data support it in natural Korean. Do not claim it is proven missing. Use no identifiers.
TRAINING PROFILE
"""+json.dumps(p,separators=(',',':'))
def payload(p):
    fields={k:{'type':'string','enum':list(d)} for k,d in [('state',states),('band',levels),('transition',moves)]}
    fields.update(name={'type':'string','description':'Korean specific scenario, under 50 characters'},evidence={'type':'string','description':'One concise sentence in Korean with a relevant statistic, under 100 characters'})
    item={'type':'object','properties':fields,'required':list(fields),'additionalProperties':False}
    sch={'type':'object','properties':{'proposals':{'type':'array','items':item,'minItems':5,'maxItems':5}},'required':['proposals'],'additionalProperties':False}
    return dict(model='openai/gpt-4.1-mini',messages=[{'role':'user','content':prompt(p)}],
                temperature=.55,max_tokens=1800,seed=1227,
                provider={'require_parameters':True,'max_price':{'prompt':0.41,'completion':1.61}},
                response_format={'type':'json_schema','json_schema':{'name':'scenarios','strict':True,'schema':sch}})
if __name__=='__main__':
    for j in range(5):
        p=profile(keepcols(pd.read_pickle(f'train/{j}.pkl')))
        Path(f'plans/{j}_input.json').write_text(json.dumps(payload(p),ensure_ascii=False,indent=2))
        print(j,len(json.dumps(payload(p),ensure_ascii=False).encode()))
