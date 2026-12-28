"""Compare the node-level, final, and held-out results without choosing a graph from them."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import output_tables as previous

R=Path(__file__).resolve().parent/'results'
OLD=R.parents[1]/'2026-12-28-types'/'results'
KEY=['dataset','fold','branch','rank']

def read(name,origin=R):
    return pd.read_csv(origin/f'{name}.csv')

def edges():
    e=read('edge_decisions')
    w=read('node_effects')
    for col in ['pre_previous','post_previous','pre','post']:
        w[col+'_mae']=(w[col]-w.goal).abs()
    avg=w.groupby(KEY).mean(numeric_only=True).reset_index().drop(columns=['seed','eligible','eligible_previous','goal_previous'])
    t=e[e['shift']!=0].merge(avg,on=KEY,validate='1:1')
    for suffix,origin in [('_old',OLD),('',R)]:
        for name,cols in [('cases',['ours_once','ours_repeat','ours_near','ours_generated']),
                          ('behavior',['ours_measure','ours_extra'])]:
            add=read(name,origin)[KEY+cols].rename(columns={k:k+suffix for k in cols})
            t=t.merge(add,on=KEY,validate='1:1')
    t=t.merge(read('behavior')[KEY+['group','hidden','held_measure','held_extra','sufficient']],on=KEY,validate='1:1')
    t['repeat_delta']=t.ours_repeat-t.ours_repeat_old
    t['raw_error_delta']=t.pre_mae-t.pre_previous_mae
    t['final_error_delta']=t.post_mae-t.post_previous_mae
    t['eligible_for_transfer']=t.sufficient & t.held_measure.notna()
    t['direct_odds_multiplier']=np.exp(t['shift'])
    t.to_csv(R/'comparison.csv',index=False)
    print(t[['condition','hidden','ours_repeat_old','ours_repeat','pre_previous_mae','pre_mae','post_previous_mae','post_mae','sufficient','held_measure','ours_measure','held_extra','ours_extra_old','ours_extra']].round(5).to_string(index=False))
    print('MAE over 21 samples',t[['pre_previous_mae','pre_mae','post_previous_mae','post_mae']].mean())
    return t

def tasks():
    k=KEY[:-1]
    old=read('tasks',OLD)
    new=read('tasks')
    w=new.merge(old[k+['Type 2','Type 1','add_min','add_max','gain']],on=k,validate='1:1',suffixes=['','_old'])
    same=read('utility_seeds')
    before=read('utility_seeds',OLD)
    def sizes(a):
        return a[(a.scope=='집단별')&(a.arm=='Type 2')].pivot(index=k,columns='seed',values='added')
    w=w.join(sizes(same).eq(sizes(before)).all(axis=1).rename('same_size'),on=k)
    w['delta_vs_previous']=w['Type 2']-w['Type 2_old']
    w.to_csv(R/'task_comparison.csv',index=False)
    print(w[(w.delta_vs_previous!=0)|~w.same_size][k+['group','Type 2_old','Type 2','same_size']])
    return w

def graph_manifest():
    rows=[]
    for row in read('edge_decisions').itertuples():
        prior=row.prior_inputs.split(' + ')
        if row.dataset=='Credit' and row.child=='PAY_AMT2':
            prior.append('PAY_0')  # baseline transition includes next status
        rows.append(dict(dataset=row.dataset,fold=row.fold,branch=row.branch,rank=row.rank,
            scenario=row.source,condition=row.condition,child=row.child,
            inspected_parent=row.parent,action=row.action,reason=row.reason,
            component='payment transition' if row.dataset=='Credit' else 'categorical DAG',
            parent_columns_before=prior,
            parent_columns_after=prior+([row.parent] if row.action=='직접 연결 추가' else []),
            shift=row.shift,center=None if pd.isna(row.center) else row.center,
            x_event=row.x_event,y_event=row.y_event))
    (R/'graphs.json').write_text(json.dumps(rows,ensure_ascii=False,allow_nan=False,indent=2)+'\n')

def workbook(t,w):
    from openpyxl import load_workbook
    from openpyxl.styles import Font,PatternFill,Alignment
    from openpyxl.utils import get_column_letter
    previous.workbook()
    path=R.parent/'Results.xlsx'
    wb=load_workbook(path)
    wb.worksheets[4]['A2']='직전 실험과 동일한 Type 1 및 비교군 수치를 사용했다. 이번 변경은 Type 2에만 적용했다.'
    for name,data,labels in [
        ('변경 7건 비교',t,{'dataset':'표','branch':'유형','condition':'생성 조건','action':'변경','parent':'입력','child':'생성 변수',
         'hidden':'가린 실측','ours_repeat_old':'이전 반복 도달','ours_repeat':'변경 후 반복 도달','goal':'학습 목표',
         'pre_previous_mae':'노드 변경 전 오차','pre_mae':'노드 변경 후 오차','post_previous_mae':'기존 최종 오차','post_mae':'이번 최종 오차',
         'held_measure':'실측 관계','ours_measure':'합성 관계','eligible_for_transfer':'관계 비교 가능'}),
        ('유지와 변경 근거',read('edge_decisions'),{'dataset':'표','branch':'유형','source':'가설','condition':'생성 조건',
         'parent':'입력','child':'생성 변수','action':'결정','reason':'근거','gain_a':'로그손실 개선 1','gain_b':'로그손실 개선 2','shift':'기울기 보정량'}),
        ('과제별 전후 비교',w,{'dataset':'표','branch':'유형','group':'가린 집단','task':'과제','Type 2_old':'직전 적중','Type 2':'이번 적중','same_size':'추가량 동일','comparable':'평가 가능'})]:
        ws=wb.create_sheet(name,0 if name.startswith('변경') else len(wb.sheetnames))
        ws.append(list(labels.values()))
        for record in data[list(labels)].itertuples(index=False,name=None):
            ws.append([None if pd.isna(v) else v for v in record])
        ws.freeze_panes='C2'
        ws.auto_filter.ref=ws.dimensions
        ws.sheet_view.showGridLines=False
        for j,k in enumerate(labels,1):
            ws.column_dimensions[get_column_letter(j)].width=46 if k in ['source','condition','task','group'] else 23
        for i,row in enumerate(ws,1):
            ws.row_dimensions[i].height=37
            for cell in row:
                cell.font=Font(name='Malgun Gothic',size=10,bold=i==1,color='FFFFFF' if i==1 else '18324D')
                cell.fill=PatternFill('solid',fgColor='0B7168' if i==1 else ('EDF4FA' if i%2==0 else 'FFFFFF'))
                cell.alignment=Alignment(vertical='center',horizontal='left',wrap_text=True)
                if isinstance(cell.value,float):cell.number_format='0.00000'
    wb.save(path)

if __name__=='__main__':
    previous.R=R
    previous.summarize()
    graph_manifest()
    workbook(edges(),tasks())
