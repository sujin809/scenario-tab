"""One aggregate-only view per training table. No fold labels or test inputs in a request."""
from pathlib import Path
import json
import os
from itertools import combinations
import numpy as np
import pandas as pd

TOP = Path(__file__).resolve().parent
WORK = Path(os.environ['NEXT'])
NAMES = ('Credit','Adult','Shoppers')
# Predicate vocabulary. Numerical cut points are recomputed in each training table.
def vocab(name, t):
    def med(col,caption):
        v = float(t[col].median())
        return (col, '>', v, f'{caption} > {v:g}')
    def binary(col,value,caption):
        return (col,'in',value,caption)
    if name=='Credit':
        return [
            binary('PAY_6',['paid in full'],'April paid in full'),
            binary('PAY_5',['no consumption'],'May inactive'),
            binary('PAY_4',['revolving credit (minimum paid)'],'June revolving'),
            binary('PAY_3',['paid in full'],'July paid in full'),
            binary('PAY_2',['revolving credit (minimum paid)'],'August revolving'),
            ('PAY_2','delay',None,'August delinquency'),
            binary('PAY_4',['no consumption'],'June inactive'),
            med('LIMIT_BAL','credit limit'),med('AGE','age')]
    if name=='Adult':
        return [
            binary('education',['Bachelors','Masters','Doctorate','Prof-school'],'bachelor or higher'),
            binary('workclass',['Private'],'private employment'),
            binary('workclass',['Self-emp-inc','Self-emp-not-inc'],'self-employed'),
            binary('occupation',['Exec-managerial','Prof-specialty'],'managerial or professional'),
            binary('marital-status',['Married-civ-spouse','Married-AF-spouse'],'married spouse present'),
            ('hours-per-week','>',40,'works over 40 hours weekly'),
            ('hours-per-week','<',35,'works under 35 hours weekly'),
            med('age','age'),('capital-gain','>',0,'positive capital gain')]
    return [
        binary('VisitorType',['Returning_Visitor'],'returning visit'),
        binary('Weekend',['True'],'weekend'),
        ('Administrative','>',0,'visited account pages'),
        ('Informational','>',0,'visited information pages'),
        med('ProductRelated','product page count'),
        binary('Month',['Nov','Dec'],'November or December'),
        ('BounceRates','>',0,'positive bounce rate'),
        med('ExitRates','exit rate'),('SpecialDay','>',0,'near special day')]

def test(t, event):
    col, op, value, _=event
    x=t[col]
    if op=='in': return x.astype(str).isin(value).to_numpy()
    if op=='delay': return x.str.contains('delay').to_numpy()
    if op=='>': return x.to_numpy(float)>value
    if op=='<': return x.to_numpy(float)<value
    raise ValueError(op)

def ids(t, events):
    a,b=events
    return 2*test(t,a).astype(int)+test(t,b).astype(int)

def profile(name,t):
    events=vocab(name,t)
    masks=[test(t,e) for e in events]
    assert not {e[0] for e in events} & {'PAY_0','BILL_AMT1','PAY_AMT1','default','income','Revenue','PageValues'}
    # A full two-way partition for each feasible pair, in original column order.
    combos={}
    for i,j in combinations(range(len(events)),2):
        if events[i][0]==events[j][0]:continue
        counts=np.bincount(2*masks[i].astype(int)+masks[j],minlength=4)
        if min(counts)>=20:
            combos[f'{i}{j}']=counts.tolist()
    allowed=set(''.join(combos))
    choices={str(i):e[3] for i,e in enumerate(events) if str(i) in allowed}
    assert len(combos)>=2
    return dict(dataset=name,rows=len(t),events=choices,counts=combos)

def body(p):
    task="""Propose realistic observed population scenarios for synthetic tabular data. Use only the given training summary. Event keys each have one digit. Each key ij in counts gives the JOINT counts of events i and j in this order [neither, j only, i only, both]. Only sufficiently supported pairs are shown.
Develop TWO different candidate ways to describe this population. For each, choose a different listed pair by its two-digit key. Write FOUR short, precise and meaningful scenario names describing people or visits in order [neither, second only, first only, both]. Use both conditions in each name. Negation means all other values, not one particular alternative. Do not infer motives, income or future outcomes. Explain the substantive connection in one sentence using a training count. Select the family that best preserves meaningful behavioral diversity, explaining the choice. No rows, IDs, outcomes or individual predictions. Write in English."""
    s={'type':'string'}
    def obj(**attrs):
        return dict(type='object',properties=attrs,required=list(attrs),additionalProperties=False)
    plan=obj(pair=dict(type='string',enum=list(p['counts'])),neither=s,second_only=s,first_only=s,both=s,rationale=s)
    schema=obj(first=plan,alternative=plan,selected=dict(type='string',enum=['first','alternative']),why=s)
    return dict(model='openai/gpt-4.1-mini',temperature=.3,seed=1227,max_tokens=1100,
                messages=[dict(role='system',content=task),dict(role='user',content=json.dumps(p,separators=(',',':')))],
                response_format={'type':'json_schema','json_schema':dict(name='candidates',strict=True,schema=schema)},
                provider=dict(require_parameters=True,max_price={'prompt':0.4,'completion':1.6}))

def packet(key):
    n=key.split('_')[0]
    t=pd.read_pickle(WORK/'train'/f'{key}.pkl')
    data=json.dumps(body(profile(n,t)),ensure_ascii=False,separators=(',',':')).encode()
    assert len(data)<4900
    return data

def order(k):
    name,g,*j=k.split('_')
    return (0 if k in ('Credit_0_0','Adult_0_0','Shoppers_2_0') else 1 if g=='bench' else 2 if j==['0'] else 3,k)
def keys():
    return sorted([f.stem for f in (WORK/'train').glob('*.pkl')],key=order)
if __name__=='__main__':
    assert len(keys())==57
    for key in keys():
        data=packet(key)
        (WORK/'profiles'/f'{key}.json').write_bytes(data)
        print(key,len(data))
