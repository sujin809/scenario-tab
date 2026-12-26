from pathlib import Path
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE,MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR, MSO_AUTO_SIZE
from pptx.oxml.xmlchemy import OxmlElement
base=Path(__file__).resolve().parent
p=Presentation(base.parent/'sjds_cluster/reports/SJDS_Cluster_Design.pptx')
for sid in list(p.slides._sldIdLst):
    p.part.drop_rel(sid.rId)
    p.slides._sldIdLst.remove(sid)
p.core_properties.title='빠진 고객을 만들어 넣으면 연체자를 더 찾을 수 있을까?'
p.core_properties.subject='카드 고객 3만 명으로 살펴본 합성 데이터의 쓰임'
p.core_properties.author='SJDS'
p.core_properties.last_modified_by='SJDS'
N='052C55'; B='235795'; G='007E78'; D='152E47'; W='FFFFFF'; M='486079'; L='D2DFE8'; F='F0F5FA'; T='E3F6F2'; O='AA4A23'; A='FFF1E9'
rgb=RGBColor.from_string
I=Inches
def rect(x,y,w,h,c):
    a=s.shapes.add_shape(MSO_SHAPE.RECTANGLE,I(x),I(y),I(w),I(h))
    a.fill.solid();a.fill.fore_color.rgb=rgb(c);a.line.fill.background()
    a.shadow.inherit=False
    return a
def txt(x,y,w,h,content,sz=13,c=D,bold=False,align='l',font='Noto Sans CJK KR'):
    a=s.shapes.add_textbox(I(x),I(y),I(w),I(h))
    tf=a.text_frame;tf.auto_size=MSO_AUTO_SIZE.NONE;tf.word_wrap=False;tf.vertical_anchor=MSO_ANCHOR.MIDDLE
    tf.margin_top=tf.margin_bottom=tf.margin_left=tf.margin_right=0
    for k,line in enumerate(content.split('\n')):
        para=tf.paragraphs[0] if k==0 else tf.add_paragraph()
        para.alignment={'l':PP_ALIGN.LEFT,'c':PP_ALIGN.CENTER,'r':PP_ALIGN.RIGHT}[align]
        para.space_after=para.space_before=Pt(0);para.line_spacing=1.12
        run=para.add_run();run.text=line;run.font.name=font;run.font.size=Pt(sz);run.font.bold=bold;run.font.color.rgb=rgb(c)
        ea=OxmlElement('a:ea');ea.set('typeface',font);run._r.get_or_add_rPr().append(ea)
    return a
def line(x,y,xx,yy,c=L,weight=1,arrow=False):
    shape=s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,I(x),I(y),I(xx),I(yy))
    shape.line.color.rgb=rgb(c);shape.line.width=Pt(weight)
    if arrow:
        tail=OxmlElement('a:tailEnd');tail.set('type','triangle');shape.line._get_or_add_ln().append(tail)
    return shape
def slide(title,sub):
    global s
    s=p.slides.add_slide(p.slide_layouts[1])
    for sh in list(s.shapes):
        sh._element.getparent().remove(sh._element)
    txt(.76,.36,8.95,.6,title,22,N,True)
    txt(.57,1.10,9.0,.46,sub,16,D,True)
    txt(3.1,7.03,3.8,.32,'UNIST Financial Engineering Lab.',10,'83888E',False,'c','Arial')
    txt(8.9,7.03,.5,.32,str(len(p.slides)),10,M,False,'r','Arial')
def table(x,y,widths,heights,data,highlight=None,left=(0,),sz=13):
    t=s.shapes.add_table(len(data),len(widths),I(x),I(y),I(sum(widths)),I(sum(heights))).table
    t.first_row=False;t.horz_banding=False
    for j,w in enumerate(widths):t.columns[j].width=I(w)
    for i,row in enumerate(data):
        t.rows[i].height=I(heights[i])
        for j,a in enumerate(row):
            cell=t.cell(i,j)
            cell.margin_left=cell.margin_right=I(.10);cell.margin_top=cell.margin_bottom=0
            cell.fill.solid();cell.fill.fore_color.rgb=rgb(N if i==0 else T if (i,j) in (highlight or set()) else F if i%2 else 'F8FAFC')
            cell.vertical_anchor=MSO_ANCHOR.MIDDLE
            cell.text_frame.word_wrap=False
            for k,st in enumerate(a.split('\n')):
                para=cell.text_frame.paragraphs[0] if not k else cell.text_frame.add_paragraph()
                para.space_after=para.space_before=Pt(0);para.line_spacing=1.08
                para.alignment=PP_ALIGN.LEFT if j in left else PP_ALIGN.CENTER
                r=para.add_run();r.text=st
                r.font.name='Noto Sans CJK KR';r.font.size=Pt(sz-.6 if i==0 else sz)
                r.font.bold=(i==0 or j==0 or (i,j) in (highlight or set()))
                r.font.color.rgb=rgb(W if i==0 else G if (i,j) in (highlight or set()) else D)
                ea=OxmlElement('a:ea');ea.set('typeface','Noto Sans CJK KR');r._r.get_or_add_rPr().append(ea)
def note(cap,body):
    line(.57,5.80,9.43,5.80)
    txt(.59,5.94,8.88,.34,cap,13,G,True)
    txt(.59,6.36,8.88,.32,body,11.6,M)
def step(y,lab,value,desc):
    txt(.6,y,1.67,.64,lab,13,G,True)
    txt(2.25,y,7.18,.36,value,14,D,True)
    txt(2.25,y+.42,7.18,.36,desc,11.8,M)
out=base/'reports'
def cells(ix,n):return {(i,j) for i in ix for j in range(n)}
def grid(header,rows,widths,highlight=[],left=(0,1),size=12.0,y=1.88,height=3.60):
    table(.57,y,widths,[.51]+[(height-.51)/len(rows)]*len(rows),[header]+rows,cells(highlight,len(header)),left,size)

def steps(rows):
    for i,row in enumerate(rows):
        y=1.99+i*1.25
        if i:line(.57,y-.21,9.43,y-.21)
        step(y,*row)
def question(y,heading,text):
    rect(.59,y,2.04,.96,N)
    txt(.59,y,2.04,.96,heading,14,W,True,'c')
    rect(2.63,y,6.79,.96,F)
    txt(2.87,y,6.40,.96,text,13,D,True)

slide('학습에서 빠진 고객을 만들어 보면','한도가 낮고 이용률이 높은 젊은 고객을 전부 빼고 시작했다')
question(1.94,'만들기','합성한 1,200명 중 1,195명이 숨겨 둔 고객 집단과 닮았다.')
question(3.15,'집단 찾기','실제 고객 3,000명을 고르면 그중 2,977명이 그 집단에 속했다.\n시나리오 조건에 가까운 순서로만 골라도 2,997명이 맞았다.')
question(4.36,'연체자 찾기','젊은 고객 중 694명을 검토하면 실제로 연체한 사람을\n실측만 학습할 때 504명, 합성 고객도 넣을 때 502명 찾았다.')
note('빠진 집단과 비슷한 고객을 만들 수 있었지만, 다음 달 연체자를 더 많이 찾지는 못했다.','대만 신용카드 고객 30,000명을 이용한 탐색 실험이다. 세 숫자가 각각 누구를 세는지 차례로 살펴본다.')

slide('어떤 고객을 숨겼나?','나이가 27세이고 한도 6만 대만달러 중 4만 2천을 쓰는 고객을 생각해 보자')
steps([('이용률 70%','여섯 달 청구액의 중앙값을 한도로 나눈다.','설명을 위해 만든 예시다. 4만 2천을 6만으로 나누면 이용률은 70%다.'),
       ('실제 30,000명','다음 달 연체 여부를 가리고 비슷한 사람끼리 다섯 집단으로 묶었다.','나이, 한도, 연체한 달 수, 전액 납부한 달 수, 청구된 달 수와 한도 대비 청구액·납부액을 썼다.'),
       ('실제 6,942명','한도가 낮고 이용률이 높은 젊은 고객이 많은 집단을 통째로 숨겼다.','이 집단의 나이 중앙값은 26세다. 특정 나이만으로 자른 집단은 아니다.')])
note('남은 실제 고객 23,058명으로만 시나리오를 제안하고 생성기를 학습했다.','숨긴 집단의 설명, 실제 연체율, 집단 중심은 생성기에 주지 않았다. 나머지 집단도 하나씩 돌아가며 숨겼다.')

slide('어떤 조합을 제안했나?','학습 고객에게서 두 조건씩은 자주 보이지만 세 가지가 함께 나타난 적은 없다')
grid(['남은 실제 고객 23,058명에서 확인한 조건','해당하는 사람'],[
['21~31세이면서 한도가 1만~8만 대만달러인 경우','846명'],
['21~31세이면서 이용률이 약 54.6%를 넘는 경우','502명'],
['한도가 1만~8만 대만달러이고 이용률이 약 54.6%를 넘는 경우','2,639명'],
['젊고, 한도가 낮고, 이용률이 높은 세 조건이 모두 맞는 경우','0명']],
[6.91,1.97],[4],(0,),13,1.98,3.38)
note('나이와 한도, 이용률의 경계는 남은 학습 고객을 네 구간으로 나눠 정했다.','세 조건 중 두 가지가 맞는 사람들을 참고해 청구·납부 내역을 만든 뒤 세 조건을 모두 만족하는지 다시 확인했다.')

slide('두 가지 생성 방법은 무엇이 달랐나?','젊은 고객을 숨겨 둔 상태에서 각각 1,200명을 만들고 비교했다')
grid(['생성할 조건을 정하는 방법','숨긴 집단에 배정된\n합성 고객의 비율','가까운 합성 예시가 생긴\n실제 고객의 비율'],[
['매달의 납부 상태 등\n개별 열의 정확한 값을 조합한 경우','5.25%','2.79%'],
['집단을 설명하는 나이·한도·이용 행동의\n구간을 조합한 경우','99.58%','34.17%']],
[3.87,2.33,2.68],[2],(0,),12.2,1.92,2.64)
txt(.6,4.83,8.83,.54,'합성 1,200명 중 1,195명이 같은 집단에 배정됐다. 실제 6,942명 중 2,372명에게 가까운 예시가 생겼다.',11.6,N,True)
note('집단을 잘 맞혀도 그 안에 있는 다양한 고객을 모두 대신할 수는 없다.','같은 집단에서 다섯 번째로 가까운 실제 이웃까지의 거리 안에 합성 고객이 있으면 가까운 예시가 생겼다고 보았다.')

slide('섞여 있는 사람 중 그 고객군을 찾을 수 있나?','다섯 번에 걸쳐 매번 실제 고객 6,000명 중 600명씩 골랐다')
grid(['젊고 한도가 낮은 고객군을 찾는 방법','선택한 3,000명 중 맞힌 수'],[
['기존 학습 고객과 멀리 떨어진 사람을 먼저 고른 경우','2,782명'],
['제안한 조건에 정확히 맞는 사람을 먼저 고른 경우','약 2,936명'],
['합성한 고객과 기존 고객의 차이를 모델에 학습시킨 경우','2,977명'],
['제안한 조건에 가까운 순서로 고른 경우','2,997명']],
[5.91,2.97],[4],(0,),12.5,1.91,3.52)
note('이 경우에는 조건과 얼마나 가까운지를 계산하는 방법이 가장 많은 고객을 찾았다.','매번 시험할 사람을 학습표에서 모두 빼고 다시 생성했다. 이번 시험의 정답은 처음에 나눈 집단에 속하는지다.')

slide('조건에 딱 맞는 사람을 빼면 어떨까?','세 가지 시나리오를 모두 벗어난 고객 중에서 다시 10%를 골랐다')
grid(['찾으려는 집단','선택 인원','조건에 가까운 순서','합성 고객으로 학습'],[
['한도가 낮고 이용률이 높은\n젊은 고객','2,706명','약 2,332명','2,404명'],
['한도가 낮고 이용률이 높은\n30대 중반 이상 중심 고객','2,807명','약 2,533명','2,082명']],
[3.04,1.36,2.24,2.24],[],(0,),12.3,1.94,2.74)
txt(.58,4.85,8.84,.56,'젊은 고객을 찾을 때는 합성 고객을 학습한 쪽이 다섯 번 중 네 번 더 많이 맞혔다.',13,G,True)
note('효과는 어느 고객을 찾는지에 따라 달라졌다. 다른 연령 집단에서는 결과가 뒤집혔다.','같은 점수를 받으면 무작위로 고르는 경우의 평균을 사용했다. 인원은 가장 가까운 정수로 표시했다.')

slide('다음 달 실제 연체자를 더 많이 찾았나?','숨겨 둔 젊은 고객 6,942명 중 위험 점수가 높은 694명을 검토한다고 가정했다')
grid(['학습에 넣은 고객','694명 중 실제 연체자'],[
['실제 고객 23,058명만 학습한 경우','504명'],
['실제 고객을 무작위로 다시 뽑아 1,200명을 추가한 경우','511명'],
['세 조건 중 두 개가 맞는 실제 고객을 1,200명 추가한 경우','500명'],
['나이·한도·이용 행동의 구간을 조합해 합성한 1,200명을 추가한 경우','502명']],
[6.46,2.42],[4],(0,),12.15,1.91,3.50)
note('실제 고객만 학습했을 때보다 2명 적었다. 이번 자료로는 개선을 확인하기 어렵다.','같은 평가 고객을 짝지어 2,000번 다시 뽑았다. 발견 인원 차이의 95% 구간은 13명 감소부터 9명 증가까지였다.')

slide('왜 고객의 특징과 연체 여부를 따로 봐야 할까?','처음에 찾은 조건을 만족하는 실제 고객과 합성 고객의 다음 달 연체율을 비교했다')
for i,(case,caption,pct,color) in enumerate([('실제 고객','2,835명 중 896명 연체',.316,N),('합성 고객','1,100명 중 253명 연체',.23,G)]):
    y=2.08+i*1.16
    txt(.64,y,1.49,.42,case,15,color,True)
    rect(2.16,y,5.66,.42,F)
    rect(2.16,y,5.66*pct/.4,.42,color)
    txt(7.98,y,1.35,.42,f'{pct:.1%}',16,color,True)
    txt(2.16,y+.50,6.68,.36,caption,11.6,M)
txt(.63,4.72,8.8,.65,'나이·한도·이용률이 비슷한데도 합성 고객의 연체율은 8.6%포인트 낮았다.',14,N,True)
note('다음 실험에서는 고객의 특징을 그대로 두고 연체 여부를 정하는 방법만 바꿔 본다.','이 차이만으로 예측 성능이 달라진 원인을 특정할 수 없다. 별도의 시기나 기관에서도 확인할 필요가 있다.')
out.mkdir(exist_ok=True)
p.save(out/'credit_cases.pptx')
