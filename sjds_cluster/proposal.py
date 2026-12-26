"""Local prompt export and structured recommendation validation. No network calls.
Use the optional reply for discussion only. Generation must recheck registry conditions on train.
"""
import argparse,json
from pathlib import Path
tasks={'adult':'소득 구간 분류. age는 연령, hours-per-week는 주당 근무 시간.',
       'default':'다음 달 연체 여부 분류. 금액 단위는 대만달러. PAY_0, PAY_2~6은 2005년 9월부터 4월까지 역순의 상태. age는 연령, limit은 신용한도, delays와 full은 연체 및 전액 납부 상태 월수, activity는 청구액 양수인 월수. util과 paid는 6개월 청구액과 납부액의 각 중앙값을 한도로 나눈 비율.',
       'shoppers':'세션 구매 여부 분류. 페이지 수와 체류 시간(초), 이탈률, 방문 유형을 사용한다.'}
def inputs(train,regions=None):
    reg=json.loads(train.read_text())
    extra=json.loads(regions.read_text()) if regions else {}
    if regions and (regions.parent!=train.parent or regions.name!=train.name.replace('train_','context_')):
        raise ValueError('Use matching per-fold registry files')
    pool=extra['selected'] if regions else reg['registry_top10']
    allow=['conditions','pair_n','pair_clusters','joint_n']
    return dict(task=tasks[train.parent.name],context=reg['context'],cuts=extra.get('cuts',{}),
                registry={f'p{i:02d}':{k:item[k] for k in allow} for i,item in enumerate(pool,1)})
def validate(obj,data):
    def check(v):
        if not v:raise ValueError('Invalid recommendation')
    def info(s):
        return isinstance(s,str) and 1<=len(s.strip())<=500
    check(isinstance(obj,dict) and set(obj)=={'selected','reason'} and info(obj['reason']))
    check(type(obj['selected']) is list and len(obj['selected'])<=3)
    seen=set()
    result=[]
    for item in obj['selected']:
        check(isinstance(item,dict) and set(item)=={'id','hypothesis','counterexample'})
        check(info(item['hypothesis']) and info(item['counterexample']) and info(item['id']))
        check(item['id'] in data['registry'])
        card=data['registry'][item['id']]
        key=frozenset(card['conditions'])
        check(len(key)==3 and key not in seen and card['joint_n']==0)
        check(len(card['pair_n'])==len(card['pair_clusters'])==3 and min(card['pair_n'])>=20)
        check(card['pair_n']==list(map(sum,card['pair_clusters'])))
        seen.add(key)
        result.append(dict(**item,**card))
    return dict(review=result,reason=obj['reason'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('train',type=Path)
    p.add_argument('--regions',type=Path)
    p.add_argument('--reply',type=Path)
    o=p.parse_args()
    data=inputs(o.train,o.regions)
    if o.reply: data=validate(json.loads(o.reply.read_text()),data)
    else:print(Path(__file__).with_name('scenario_prompt.md').read_text())
    print(json.dumps(data,ensure_ascii=False,indent=2))
