"""Describe only after generation. Definitions are never passed to the sampler."""
from assess_mask import rules
from split_data import pd, np, raw, FOLDS, NAMES
from score_two import SOURCE, WORK, HERE
from sklearn.cluster import KMeans
from scipy.optimize import linear_sum_assignment


def describe(n,t,g):
    _,base=rules(n,t)[1][g]
    if n=='Credit':
        pos=t[[f'BILL_AMT{i}' for i in range(2,7)]].gt(0).sum(axis=1)
        any_pay=t[[f'PAY_AMT{i}' for i in range(2,7)]].gt(0).any(axis=1)
        return [
            ('이월이 잦은 미혼 여성',base,'이월이 잦은 20대 미혼 여성',base&t.AGE.between(20,29)),
            ('이월이 잦은 기혼 고객',base,'이월이 잦은 기혼 여성',base&t.SEX.eq('female')),
            ('청구와 연체가 반복된 고객',base&pos.ge(3),'연체가 잦은 대학 학력 고객',base&t.EDUCATION.eq('university')),
            ('납부 이력이 있고 전액 납부가 잦은 고객',base&any_pay,'전액 납부가 잦은 여성',base&t.SEX.eq('female')),
            ('카드 미사용이 잦은 여성',base&t.SEX.eq('female'),'카드 미사용이 잦은 대학원 학력 고객',base&t.EDUCATION.eq('graduate school'))
        ][g]
    if n=='Adult':
        private=t.workclass.eq('Private')
        twenties=t.age.between(20,29)
        return [
            ('고용 형태와 직종을 모두 미기재한 응답자',base,'두 항목을 미기재한 주 40시간 근로자',base&t['hours-per-week'].eq(40)),
            ('민간 부문에서 일하는 미혼·이혼 여성',base&private,'20대 미혼·이혼 여성',base&twenties),
            ('미혼 남성',base,'20대 미혼 남성',base&twenties),
            ('민간 부문에서 일하는 배우자 동거 기혼 남성',base&private,'주 40시간 근무하는 배우자 동거 기혼 남성',base&t['hours-per-week'].eq(40)),
            ('고졸 기능·기계 조작직 기혼 남성',base&t.education.eq('HS-grad'),'주 40시간 근무하는 기능·기계 조작직 기혼 남성',base&t['hours-per-week'].eq(40))
        ][g]
    weekday=t.Weekend.eq('False')
    acct=t.Administrative.gt(0)
    return [
        ('5월에 재방문한 이용자',base,'5월에 평일 재방문한 이용자',base&weekday),
        ('11월에 재방문한 이용자',base,'11월에 계정 페이지를 본 재방문자',base&acct),
        ('운영체제 코드 3을 쓴 평일 재방문자',base&weekday,'같은 운영체제에서 계정 페이지를 본 재방문자',base&acct),
        ('계정 페이지를 본 신규 방문자',base&acct,'평일에 계정 페이지를 본 신규 방문자',base&acct&weekday),
        ('브라우저 코드 1을 쓴 평일 재방문자',base&weekday,'같은 브라우저에서 계정 페이지를 건너뛴 재방문자',base&~acct)
    ][g]


def profile(n):
    t=raw(n)
    ref=np.load(SOURCE/f'{n}_split.npz')
    y=ref['labels']
    x=ref['real']
    scores=[]
    for seed in range(10):
        ix=np.random.default_rng(2100+seed).choice(len(y),int(.8*len(y)),replace=False)
        km=KMeans(n_clusters=5,n_init=10,random_state=2100+seed).fit(x[ix])
        v=km.predict(x)
        overlap=np.bincount(y*5+v,minlength=25).reshape(5,5)
        i,j=linear_sum_assignment(-overlap)
        scores.append(overlap[i,j]/(np.bincount(y)+np.bincount(v)[j]-overlap[i,j]))
    col,val,title={'Credit':('default','yes','다음 달 채무불이행'),
                   'Adult':('income','>50K','연소득 5만 달러 초과'),
                   'Shoppers':('Revenue','True','구매 발생')}[n]
    target=t[col].eq(val)
    assert 0<target.mean()<1
    rows=[]
    for g in range(5):
        label,b,example,e=describe(n,t,g)
        ix=y==g
        extra=np.nan
        if n=='Adult':
            a=t['marital-status'].eq('Never-married')&t.sex.eq('Male')&t.age.between(30,39)&t.workclass.str.startswith('Self-emp')
            extra=a[ix].sum()
        rows.append(dict(dataset=n,fold=g,profile=label,held=ix.sum(),joint=b[ix].sum(),
                         share=b[ix].mean(),outside=b[~ix].mean(),gap=b[ix].mean()-b[~ix].mean(),
                         example=example,example_n=e[ix].sum(),example_share=e[ix].mean(),
                         outcome=title,outcome_rate=target[ix].mean(),other_rate=target[~ix].mean(),
                         stability=np.mean(scores,axis=0)[g],single_self_employed_men_30s=extra))
    return rows


if __name__=='__main__':
    data=pd.DataFrame([r for n in NAMES for r in profile(n)])
    print(data[['profile','share','outside','stability','single_self_employed_men_30s']].round(3))
    data.to_csv(HERE/'results/profiles.csv',index=False)
