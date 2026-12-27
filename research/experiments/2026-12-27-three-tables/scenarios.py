"""Build independent, training-only evidence packets. No serving keys needed."""
from tables import *
from itertools import product

# (identifier, display name, column, predicate, possible roles)
EVENTS={
 'Adult':[
 ('degree','학사 이상','education',['Bachelors','Masters','Doctorate','Prof-school'],'a'),
 ('school','고졸','education',['HS-grad'],'a'),
 ('college','대학 일부 이수','education',['Some-college'],'a'),
 ('married','기혼·배우자 동거','marital-status',['Married-civ-spouse','Married-AF-spouse'],'a'),
 ('never','미혼','marital-status',['Never-married'],'a'),
 ('self','자영업','workclass',['Self-emp-inc','Self-emp-not-inc'],'ab'),
 ('gov','공공부문 종사','workclass',['Local-gov','State-gov','Federal-gov'],'ab'),
 ('private','민간 고용','workclass',['Private'],'a'),
 ('professional','전문직','occupation',['Prof-specialty'],'b'),
 ('manager','관리직','occupation',['Exec-managerial'],'b'),
 ('sales','판매직','occupation',['Sales'],'b'),
 ('craft','기능직','occupation',['Craft-repair'],'b'),
 ('overtime','주 40시간 초과 근무','hours-per-week',40,'b'),
 ('short','주 35시간 미만 근무','hours-per-week',-35,'b'),
 ('fixed','주 40시간 근무','hours-per-week',[40],'b')],
 'Credit':[(i,k,'PAY_6',levels,'ab') for i,k,levels in [
  ('idle','미사용 표시',['no consumption']),('full','전액 납부 표시',['paid in full']),
  ('roll','이월 표시',['revolving credit (minimum paid)']),
  ('late','연체 표시',[f'{j} month(s) delay' for j in range(1,10)])]],
 'Shoppers':[
 ('weekend','주말 방문','Weekend',['True'],'a'),
 ('weekday','평일 방문','Weekend',['False'],'a'),
 ('new','신규 방문','VisitorType',['New_Visitor'],'a'),
 ('return','재방문','VisitorType',['Returning_Visitor'],'a'),
 ('info','정보 페이지 방문','Informational',0,'ab'),
 ('noinfo','정보 페이지 미방문','Informational',[0],'a'),
 ('admin','계정 페이지 방문','Administrative',0,'ab'),
 ('noadmin','계정 페이지 미방문','Administrative',[0],'a'),
 ('deep','상품 페이지 다수 열람','ProductRelated','q75','b'),
 ('few','상품 페이지 소수 열람','ProductRelated','q25','b'),
 ('noexit','종료율 0','ExitRates',[0],'b'),
 ('high_exit','종료율 상위 구간','ExitRates','q75','b'),
 ('bounce','이탈률 양수','BounceRates',0,'b'),
 ('nobounce','이탈률 0','BounceRates',[0],'b')]
}
CHECK={'Adult':'capital-gain','Credit':'PAY_AMT2','Shoppers':'ProductRelated_Duration'}
FUTURE=['PAY_0','PAY_AMT1','BILL_AMT1']

def catalog(name,t):
    out={}
    for key,label,k,v,role in EVENTS[name]:
        if isinstance(v,str):
            cut=float(t[k].quantile(float(v[1:])/100))
            v=cut if v=='q75' else -cut-1 # counts <= lower quartile
            label+=(' (>'+f'{cut:.4g}'+')' if v>=0 else ' (≤'+f'{cut:g}'+')')
        out[key]=(label,k,v,role)
    return out

def check_event(name,t,cut):
    x=t[CHECK[name]].to_numpy()
    return x==0 if name=='Credit' else x>cut

def extra_cut(name,t):
    return float(t[CHECK[name]].median()) if name=='Shoppers' else 0

def mask(a,v):
    if isinstance(v,list):return np.isin(np.asarray(a),v)
    return np.asarray(a)>v if v>=0 else np.asarray(a)<-v

def flags(name,t,cat,pair):
    a,b=pair
    _,k,v,_=cat[a]
    _,l,z,_=cat[b]
    if name=='Credit':
        x=t[['PAY_'+str(i) for i in range(6,1,-1)]].values
        return mask(x[:,:-1],v),mask(x[:,1:],z)
    return mask(t[k],v)[:,None],mask(t[l],z)[:,None]

def describe(name,cat,pair):
    a,b=[cat[key][0] for key in pair]
    if name=='Credit':return f'{a} 다음 달에 {b}'
    return f'{a} 집단에서 {b}'

def latent(name,t,cat,pair):
    a,b=flags(name,t,cat,pair)
    # Every row preference used at a node, including the number of opportunities.
    return a[:,0].astype(int)*25 + a.sum(1)*5 + (a&b).sum(1)

def profile(name,t):
    excluded=[TARGET[name]]+({'Credit':FUTURE,'Shoppers':['PageValues']}.get(name,[]))
    t=t.drop(columns=excluded)
    c=catalog(name,t)
    order=list(PARENTS[DB[name]])
    tab={}
    extra=check_event(name,t,extra_cut(name,t))
    for a,b in product(c,repeat=2):
        if 'a' not in c[a][3] or 'b' not in c[b][3]:continue
        if name!='Credit' and order.index(c[a][1])>=order.index(c[b][1]):continue
        x,y=flags(name,t,c,(a,b))
        if min(x.sum(),(~x).sum(),y.sum(),(~y).sum())<50:continue
        people=(x&y).any(1)
        if people.sum()<10 or (x&~y).sum()<10:continue
        tab[a+'+'+b]=[int(x.sum()),int((x&y).sum()),round(100*y[x].mean(),2),
                      round(100*y[~x].mean(),2),round(100*extra[people].mean(),2)]
    return dict(table=name,rows=len(t),events={k:v[0] for k,v in c.items()},
                unforced={'Adult':'positive capital gain','Credit':'zero August payment',
                    'Shoppers':'total product time above training median'}[name],
                unforced_pct=round(100*extra.mean(),2),pairs=tab)

def payload(p):
    msg="""You design hypotheses about underrepresented groups. You see a single training table of aggregates. No outside information. Choose exactly three DIFFERENT pair keys from pairs, ranked most plausible and useful first. Vary the first event. Each proposal hypothesizes a population where A is more frequent and the conditional probability of B given A increases. Prioritize coherent surprising but supported shifts, not merely the largest existing group. A+B means A then B within a record; ONLY Credit means successive months over April-August (A at start more frequent, B favored after A each transition). Each entry gives [count A, count A and B, percent B given A, percent B given not A, percent unforced among rows matching at least once]. Predict whether the unforced event is higher or lower in your proposed population than the overall training rate. Do not assert causation, invent new attributes or use target outcomes. Give one short Korean reasoning sentence grounded in the aggregate patterns for each. Use exact keys without spaces.
"""
    item=dict(type='object',properties=dict(pair=dict(type='string',enum=list(p['pairs'])),
                forecast=dict(type='string',enum=['higher','lower']),reason_ko=dict(type='string')),
              required=['pair','forecast','reason_ko'],additionalProperties=False)
    schema=dict(type='object',properties={'plans':dict(type='array',items=item,minItems=3,maxItems=3)},
                required=['plans'],additionalProperties=False)
    return dict(model='openai/gpt-4.1-mini',temperature=.4,seed=1227,max_tokens=1200,
                provider={'require_parameters':True,'max_price':{'prompt':.41,'completion':1.61}},
                response_format=dict(type='json_schema',json_schema=dict(name='plans',strict=True,schema=schema)),
                messages=[dict(role='user',content=msg+json.dumps(p,ensure_ascii=False,separators=(',',':')))])

def getplans(name,g):
    path=STUDY/'plans'/f'{name}_{g}'
    t=pd.read_pickle(OUT/name/f'train{g}.pkl')
    p=profile(name,t)
    assert json.loads(path.with_suffix('.input.json').read_text())==payload(p)
    plans=json.loads(path.with_suffix('.output.json').read_text())['plans']
    assert len(plans)==3 and len({v['pair'] for v in plans})==3
    assert all(v['pair'] in p['pairs'] and v['forecast'] in ['higher','lower'] for v in plans)
    return t,plans

if __name__=='__main__':
    for n in NAMES:
        for g in range(5):
            p=profile(n,pd.read_pickle(OUT/n/f'train{g}.pkl'))
            raw=json.dumps(payload(p),ensure_ascii=False,separators=(',',':'))
            path=STUDY/'plans'/f'{n}_{g}.input.json'
            assert not path.exists() or path.read_text()==raw
            path.write_text(raw)
            print(n,g,p['rows'],len(p['pairs']),len(raw.encode()))
