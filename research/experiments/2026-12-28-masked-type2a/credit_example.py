"""Illustrate an already discussed Credit rule with two non-prescribed payment columns."""
import pandas as pd

from pilot import HERE, SEEDS, cases, directory, split


def example():
    case = next(c for c in cases() if c['dataset']=='Credit' and c['fold']==0 and c['rank']==2)
    assert case['triple']=='idle5+roll2+positive4'
    root = directory(case)
    _, hidden, _ = split(case)
    records = []
    frames = [('가린 실측',hidden), ('별도 Type 1에서 같은 조건',pd.read_pickle(root/'matched.pkl'))]
    frames += [(f'2-A 시드 {s}', pd.read_pickle(root/f'scenario{s}.pkl')) for s in SEEDS]
    for label,df in frames:
        june = df.PAY_AMT4.gt(0)
        july = df.PAY_AMT3.gt(0)
        records.append(dict(sample=label, n=len(df), june_payment=june.sum(), july_payment=july.sum(),
                            both_months=(june & july).sum(), both_rate=(june & july).mean()))
    pd.DataFrame(records).to_csv(HERE/'results/credit_example.csv',index=False)


if __name__ == '__main__':
    example()
