"""Paired close-ups, with the viewport determined solely by the masked real group."""
from types import SimpleNamespace
from volume_maps import (NAMES, HERE, FIG, GREEN, INK, MID, RULE, HEAD, COL, PRIVATE,
                  plt, np, text, rule, panels, layer, caption, legend, table, data, PdfPages)


def detail(n,old,real,labels,synth,pdf):
    mask = labels==old.fold
    limits = real[mask]
    batches = np.load(PRIVATE/f'{n}_{old.fold}'/'batches.npz')
    a,b = [batches[k].any(axis=0) for k in ('type1','type2')]
    r = SimpleNamespace(dataset=n,fold=old.fold,per_type=30000,hidden=mask.sum(),
                        type1=a.sum(),type2=b.sum(),type2_only=(b&~a).sum(),both=(b&a).sum())
    assert r.type2>=old.type2 and r.type1>=old.type1
    f=plt.figure(figsize=(16,10.4))
    text(f,.03,.946,f'{n}   /   {old.group}',22,INK,True)
    text(f,.97,.945,'군집을 나눈 UMAP    ·    가린 군집 확대',13,MID,True,'right')
    text(f,.03,.881,f'가린 실측 {old.hidden:,}건 중 Type 2가 도달한 수는 {old.type2:,}건에서 {r.type2:,}건으로, 이 중 Type 2만 도달한 수는 {old.type2_only:,}건에서 {r.type2_only:,}건으로 집계됐다.',14,MID)
    legend(f,.818,12.5)
    left,step,w=.137,.211,.201
    text(f,.03,.76,'유형별 생성량',12,INK,True)
    for k in range(4):
        text(f,left+k*step+w/2,.76,HEAD[k],13.2,COL[k],True,'center')
        rule(f,left+k*step,.736,w,COL[k],.003)
    rule(f,.03,.736,.096,INK,.003)
    for j,row in enumerate((old,r)):
        top=.722-j*.295
        text(f,.03,top-.093,f'{row.per_type:,}행',17,INK,True)
        text(f,.03,top-.14,'두 유형 모두',11.2,MID)
        text(f,.03,top-.172,f'{row.both:,}건 도달',11.2,MID)
        for k in range(4):
            ax=panels(f,[left+k*step,top-.232,w,.23],limits)
            layer(ax,k,row,real,labels,synth,zoom=True)
            text(f,left+k*step+w/2,top-.256,caption(row,k),12.8,COL[k],True,'center')
    rule(f,.03,.13,.94,RULE,.0015)
    text(f,.03,.09,'가린 실측이 모두 보이도록 같은 범위를 확대했다. 화면 밖의 합성 행도 평가에 포함했다. 각 비율의 분모는 가린 군집 전체다.',11.5,MID)
    text(f,.03,.052,'도달 여부는 투영 전 변수로 판정했다. 마지막 열은 실제 행의 위치를 회색으로 깔고, Type 1이 놓친 사례 중 Type 2가 도달한 행만 초록색으로 표시했다.',11.5,MID)
    if n=='Shoppers' and old.fold==2:
        f.savefig(FIG/'Shoppers_weekend.png',dpi=170)
    pdf.savefig(f,dpi=140)
    plt.close(f)
    print(n,old.fold,flush=True)


if __name__=='__main__':
    import time
    with PdfPages(HERE/'Cluster_zoom.pdf') as pdf:
        for n in NAMES:
            for i in range(1200):
                if all((PRIVATE/f'{n}_{g}'/'projected.npy').exists() for g in range(5)):
                    break
                time.sleep(1)
            real,labels,synth=data(n,30000)
            for row in table(n,9000).itertuples():
                path=PRIVATE/f'{n}_{row.fold}'/'batches.npz'
                for i in range(1200):
                    if path.exists():break
                    time.sleep(1)
                detail(n,row,real,labels,synth,pdf)
