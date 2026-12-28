"""Trace existing 2-B verdicts from public aggregates. No generation or regrading."""
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
KEY = ['dataset', 'fold', 'rank']


def read(folder, name):
    return pd.read_csv(folder / 'results' / (name + '.csv'))


def trace():
    common = HERE.parent / '2026-12-28-common'
    edges = HERE.parent / '2026-12-28-edges'
    initial = read(common, 'rules')
    original = initial[KEY + ['situation', 'scenario', 'triple', 'plausible', 'compatible',
                              'reasoned', 'caution', 'base', 'direction', 'prediction']]
    original = original.rename(columns={'triple': 'reviewed_triple', 'scenario': 'reviewed_condition'})
    selected = read(edges, 'selected').query("branch == 'B'")
    final = selected[KEY + ['condition', 'triple', 'full', 'half_a', 'half_b']]
    verdict = read(HERE, 'verification').query("branch == 'B'")
    count = read(HERE, 'b_conditions')
    cases = verdict.merge(original, on=KEY + ['situation', 'caution'], validate='1:1')
    cases = cases.merge(final, on=KEY + ['condition'], validate='1:1')
    cases = cases.merge(count, on=KEY + ['branch', 'condition'], validate='1:1')
    assert len(cases) == len(verdict) == len(count) == 33
    cases['changed'] = [set(a.split('+')) != set(b.split('+'))
                        for a, b in zip(cases.reviewed_triple, cases.triple)]
    assert cases.changed.sum() == 31
    assert cases.loc[cases.decision.eq('통과'), 'changed'].sum() == 4
    cases = cases[cases.repeat_110k > 0].copy()
    assert len(cases) == 3 and cases.repeat_110k.sum() == 15
    assert cases.decision.eq('보류').all() and cases.structural.all()
    assert cases.independent.all() and cases.plausible.all() and cases.compatible.all()
    assert cases.direction.eq('lower').all()
    detail = read(HERE, 'verification_seeds').query("branch == 'B'")
    z = cases.merge(detail, on=KEY + ['branch'], validate='1:m')
    assert len(z) == 9 and z.invalid.sum() == z.copies.sum() == 0
    # Remove the alignment sign. Changes in the report are ordinary percentage points.
    z['gap_generated'] = z.base - z.relation_change
    z['extra_shift'] = z.extra_change.where(z.prediction.eq('higher'), -z.extra_change)
    for _, group in z.groupby(KEY):
        a = group.iloc[0]
        assert set(group.seed) == {101, 202, 303}
        assert group.relation_change.gt(0).sum() == a.relation_matches
        assert group.extra_change.gt(0).sum() == a.extra_matches
        print(a.reviewed_condition, '→', a.condition, '추가 반복 도달', a.repeat_110k)
        print('주요 관계의 학습 격차와 세 번의 생성 격차 (%p)',
              [round(float(v) * 100, 2) for v in [a.base, *group.gap_generated]])
        print('추가 행동의 학습 대비 변화 (%p)', (group.extra_shift * 100).round(2).tolist())
        print('사전 관계 설명 충분', a.reasoned, '판정', a.decision, a.reason)


if __name__ == '__main__':
    trace()
