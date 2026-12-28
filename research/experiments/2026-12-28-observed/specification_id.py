"""Resolve the chosen narrative using the training vocabulary; never use the model's count."""
import re
from candidates import TOP,WORK,ids,profile,vocab,test,json,np,pd

# Regexes are in exactly the same order as the named events. Fail on ambiguity.
PATTERNS={
 'Adult':['bachelor','private','self.employ','managerial|professional','married|spouse',
          'over 40|> ?40','under 35|< ?35',r'\bage\b|older than','capital gain'],
 'Credit':['april','may','june (?:and august )?revolving','july','august revolving',
           'august delinquen','june inactiv','credit limit',r'\bage\b'],
 'Shoppers':['returning|returned','weekend','account','information','product page','november',
             'bounce','exit rate','special day']}
WORDS={
 'Credit':['4월 전액 납부','5월 미사용','6월 이월','7월 전액 납부','8월 이월','8월 연체','6월 미사용','신용한도','나이'],
 'Adult':['학사 이상','민간 고용','자영업','관리·전문직','기혼 및 배우자 동거','주 40시간 초과','주 35시간 미만','나이','양도소득 발생'],
 'Shoppers':['재방문','주말 방문','계정 페이지 방문','정보 페이지 방문','상품 페이지 수','11·12월 방문','이탈률 양수','종료율','특별일 인접']}
def decode(n,s):
    return ''.join(str(i) for i,pat in enumerate(PATTERNS[n]) if re.search(pat,s.lower()))

def bind(key,t):
    n=key.split('_')[0]
    a=json.loads((TOP/'plans'/f'{key}.json').read_text())
    p=a['proposal']
    selected=p[p['selected']]
    text=selected['both']
    pair=decode(n,text)
    evidence=profile(n,t)
    assert pair in evidence['counts'], (key,pair,text)
    indices=list(map(int,pair))
    events=[vocab(n,t)[i] for i in indices]
    count=np.bincount(ids(t,events),minlength=4)
    assert count.tolist()==evidence['counts'][pair] and count.sum()==len(t)
    def label(i):
        word=WORDS[n][i]
        if word in ('나이','신용한도','상품 페이지 수','종료율'):
            word+=f' {vocab(n,t)[i][2]:g} 초과'
        return word
    info=dict(table=key,dataset=n,selected=p['selected'],scenario=text,
              event_a=label(indices[0]),event_b=label(indices[1]),
              column_a=events[0][0],column_b=events[1][0],pair=pair,returned=selected['pair'],
              corrected=pair!=selected['pair'],train=len(t),cost=a['cost'])
    return events,info

def quota(count,n):
    ideal=np.array(count)*n/sum(count)
    q=np.floor(ideal).astype(int)
    q[np.argsort(q-ideal,kind='stable')[:n-q.sum()]]+=1
    assert q.sum()==n
    return q
