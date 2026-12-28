"""A self-contained CSS viewer using only transparent plot layers, no row records."""
from base64 import b64encode
from io import BytesIO

from main_figure import DIMS, HERE, draw, plt, read_maps

STYLE = """
*{box-sizing:border-box}
body{margin:0;color:#192334;background:#f4f6f9;font:16px/1.5 system-ui,sans-serif}
main{max-width:1480px;margin:0 auto;padding:30px 3.5%}
h1,h2,h3,p{margin:0}
h1{font:bold 32px/1.35 Georgia,serif}
p{color:#506176}
input{position:absolute;width:1px;height:1px;opacity:0}
nav,.legend{display:flex;flex-wrap:wrap;align-items:center;gap:8px}
nav{padding:18px 0 14px}
.legend{padding:0 0 24px}
label{padding:7px 18px;border-radius:6px;background:white;border:1px solid #cdd4df;
cursor:pointer;font-weight:600;transition:background .1s}
label:hover{border-color:#677287}
.legend label{display:flex;gap:8px;align-items:center;color:#728199;border-style:dashed}
.legend label:before{content:"";width:12px;height:12px;border:1px solid var(--c);border-radius:50%}
.legend label[for=t2]:before{transform:rotate(45deg);border-radius:0;width:10px;height:10px}
.legend span{font-size:13px;margin-left:6px;color:#576477}
section{display:none}
header{display:flex;gap:18px;align-items:baseline;flex-wrap:wrap;margin-bottom:10px}
h2{font:bold 24px/1.35 Georgia,serif}
header p{font-size:14px}
.plots{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
article{border:1px solid #d9dee5;background:white;border-radius:9px;overflow:hidden}
h3{text-align:center;font-size:17px;margin-top:14px}
h3 small{display:block;font-size:13px;color:#647286;font-weight:400}
.plot{width:100%;aspect-ratio:635/426;position:relative}
img{display:none;position:absolute;inset:0;width:100%;height:100%}
footer{font-size:14px;line-height:1.7;color:#47586b;margin-top:20px}
@media(max-width:760px){main{padding:18px 12px}.plots{grid-template-columns:1fr}
h1{font-size:26px}label{font-size:14px;padding:7px 11px}header{gap:4px 12px}
.legend span{display:block;width:100%;margin-left:0}}
"""
STATES = {"real": ("실측 학습표", "#92979e"), "t1": ("Type 1", "#1377b9"), "t2": ("Type 2", "#9340b5")}
INFO = {
    "Credit": ("4~8월 상환 상태와 한도 대비 청구·납부액", "9월 기록과 인구 특성 등 포함"),
    "Adult": ("나이·혼인·교육·직종·고용 형태·근로시간", "자본 이득과 손실, 가족 관계 등 포함"),
    "Shoppers": ("페이지 방문 수와 상품 체류 시간, 이탈률 등", "월·접속 환경·추가 체류 시간 등 포함"),
}


def layers(data):
    fig = plt.figure(figsize=(6.35, 4.26), dpi=200)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.axis("off")
    draw(ax, data)
    assert len(ax.collections) == 3
    for i, key in enumerate(STATES):
        for j, layer in enumerate(ax.collections):
            layer.set_visible(i == j)
        stream = BytesIO()
        fig.savefig(stream, transparent=True, format="png", dpi=200)
        yield f'<img alt="" class="{key}" src="data:image/png;base64,{b64encode(stream.getvalue()).decode()}">'
    plt.close(fig)


def write():
    controls, tabs, legend, sections = [], [], [], []
    style = STYLE
    for i, name in enumerate(DIMS):
        checked = "checked" if not i else ""
        controls.append(f'<input type="radio" id="{name}" name="dataset" {checked}>')
        tabs.append(f'<label for="{name}">{name}</label>')
        style += f"""
#{name}:checked ~ .{name} {{display:block}}
#{name}:checked ~ nav [for={name}] {{background:#19283f;color:white;border-color:#19283f}}
#{name}:focus-visible ~ nav [for={name}] {{outline:3px solid #35abc5}}
"""
    for key, (label, color) in STATES.items():
        controls.append(f'<input type="checkbox" id="{key}" checked>')
        legend.append(f'<label for="{key}" style="--c:{color}">{label}</label>')
        style += f"""
#{key}:checked ~ section .{key} {{display:block}}
#{key}:checked ~ .legend [for={key}] {{border:1px solid {color};color:#16283e}}
#{key}:checked ~ .legend [for={key}]:before {{background:{color}}}
#{key}:focus-visible ~ .legend [for={key}] {{outline:3px solid #35abc5}}
"""
    for name, dims in DIMS.items():
        maps = read_maps(name)
        head = (f'<section class="{name}"><header><h2>{name}</h2><p>실측 학습표 {len(maps[0]["real"]):,}행'
                '　·　Type 1과 Type 2 각각 10,000행</p></header><div class="plots">')
        cards = []
        for title, count, subtitle, data in zip(["군집을 나눌 때 쓴 특성", "두 표에 공통인 설명 변수"],
                                                 dims, INFO[name], maps, strict=True):
            cards.append(f'<article><h3>{title} {count}개<small>{subtitle}</small></h3>'
                         f'<div class="plot">{"".join(layers(data))}</div></article>')
        sections.append(head + "".join(cards) + "</div></section>")
    html = f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SJDS · Joint UMAP</title><style>{style}</style></head>
<body><main>
<h1>Joint UMAP</h1>
<p>같은 행을 두 가지 특성 구성으로 비교합니다. 표시할 집단을 선택해 보세요.</p>
{"".join(controls)}
<nav aria-label="데이터셋">{"".join(tabs)}</nav>
<div class="legend">{"".join(legend)}<span>색을 끄거나 켜도 점의 위치는 그대로입니다.</span></div>
{"".join(sections)}
<footer>두 그림 모두 실측 학습표와 두 합성표를 함께 투영했습니다. 가린 실측 집단은 표시하지 않았습니다.<br>
각 그림은 좌표계가 독립적입니다. 오른쪽에서는 특성과 전처리, 거리 함수, 시드가 함께 달라집니다.
점 사이의 거리만으로 새로운 집단의 존재나 복원 성능을 판단할 수 없습니다.</footer>
</main></body></html>"""
    (HERE / "Joint_UMAP.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    write()
