"""Native PowerPoint illustrations. Rebuild from the archived PNG with Python and LibreOffice."""
from pathlib import Path
import argparse, math, csv, gzip, json, statistics, subprocess, tempfile
from pptx import Presentation
from pptx.util import Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN, MSO_AUTO_SIZE
from pptx.enum.shapes import MSO_SHAPE as Shape, MSO_CONNECTOR
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.oxml.xmlchemy import OxmlElement
root=Path(__file__).resolve().parent
INK='19354D';TEAL='00796D';BLUE='265DA6';RUST='BB501D';GREY='546D82';VIO='734889'
W='FFFFFF';T='D9F2EB';B='E0ECFD';A='FFE9D8';G='EDF2F6';HAIR='B1C4D3';V='EEE7F6'
rgb=RGBColor.from_string

def start(h):
    global ppt,slide
    ppt=Presentation()
    ppt.slide_width=Pt(510)
    ppt.slide_height=Pt(h)
    ppt.core_properties.author='Zixi Wang and Weimin Wu'
    ppt.core_properties.title='Multi-robot rendezvous'
    slide=ppt.slides.add_slide(ppt.slide_layouts[6])
    bg=slide.background.fill
    bg.solid()
    bg.fore_color.rgb=rgb(W)

def tile(x,y,w,h,c,edge=None,lw=.6,shape=Shape.RECTANGLE,label='Element'):
    obj=slide.shapes.add_shape(shape,Pt(x),Pt(y),Pt(w),Pt(h))
    obj.name=label
    if c:
        obj.fill.solid()
        obj.fill.fore_color.rgb=rgb(c)
    else:
        obj.fill.background()
    if edge:
        obj.line.color.rgb=rgb(edge)
        obj.line.width=Pt(lw)
    else:
        obj.line.fill.background()
    obj.shadow.inherit=False
    for ref in obj._element.xpath('.//a:effectRef'):ref.set('idx','0')
    return obj

def write(obj,t,size=8.6,fg=INK,b=False,align='center',font='Liberation Sans',variable=False):
    obj.name=t.replace('\n',' ')
    f=obj.text_frame
    f.clear()
    f.margin_left=f.margin_right=f.margin_top=f.margin_bottom=0
    f.vertical_anchor=MSO_ANCHOR.MIDDLE
    f.word_wrap=False
    f.auto_size=MSO_AUTO_SIZE.NONE
    for i,row in enumerate(t.split('\n')):
        p=f.add_paragraph() if i else f.paragraphs[0]
        p.alignment={'center':PP_ALIGN.CENTER,'left':PP_ALIGN.LEFT,'right':PP_ALIGN.RIGHT}[align]
        p.line_spacing=Pt(size*1.18)
        p.space_before=p.space_after=Pt(0)
        parts=[row[:1],row[1:]] if variable else [row]
        for j,part in enumerate(parts):
            r=p.add_run()
            r.text=part
            r.font.name=font
            r.font.size=Pt(size)
            r.font.bold=b
            r.font.italic=variable and j==0
            r.font.color.rgb=rgb(fg)
    return obj

def label(x,y,s,w=60,h=13,**opts):
    return write(tile(x-w/2,y-h/2,w,h,None),s,**opts)

def dot(x,y,d=5,c=INK,edge=None,lw=.7,t=None,size=8.6,fg=W):
    obj=tile(x-d/2,y-d/2,d,d,c,edge,lw,Shape.OVAL,'Node')
    if t is not None:write(obj,t,size,fg,True)
    return obj

def line(x,y,X,Y,c=INK,w=.75,arrow=False,dash=False,name='Link'):
    s=slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,Pt(x),Pt(y),Pt(X),Pt(Y))
    s.name=name
    for ref in s._element.xpath('.//a:effectRef'):ref.set('idx','0')
    s.line.color.rgb=rgb(c)
    s.line.width=Pt(w)
    if dash:s.line.dash_style=MSO_LINE_DASH_STYLE.DASH
    if arrow:
        e=OxmlElement('a:tailEnd')
        e.set('type','triangle')
        e.set('w','med')
        e.set('len','med')
        s.line._get_or_add_ln().append(e)
    return s

def path(pts,c=INK,w=.8,arrow=False,dash=False):
    for i,(a,b) in enumerate(zip(pts,pts[1:])):
        line(*a,*b,c,w,arrow and i==len(pts)-2,dash)
def group(items,name):
    g=slide.shapes.add_group_shape(items)
    g.name=name
    return g
def title(x,w,t):
    label(x+w/2,8,t,w,14,b=True,size=9.4,align='left')
def skill(x,y,which,k=1):
    # Silhouettes of a fork and opposing jaws. Each glyph is an editable group.
    color=TEAL if which==0 else BLUE
    points=[(-5,-5,2,10),(-3,-4,9,1.9),(-3,2.1,9,1.9)] if which==0 else [
              (-6,-.95,4,1.9),(-3,-5,1.9,10),(-1.2,-5,6,1.9),(-1.2,3.1,6,1.9),(3.2,-3.5,1.6,1.7),(3.2,1.8,1.6,1.7)]
    return group([tile(x+i*k,y+j*k,w*k,h*k,color) for i,j,w,h in points],['Lift','Clamp'][which])
def picture(x,y,w):
    pic=slide.shapes.add_picture(str(root/'station.png'),Pt(x),Pt(y),Pt(w))
    pic.name='Studio illustration of two workstations'
    return pic
def save(n):
    ppt.save(root/(n+'.pptx'))
    with tempfile.TemporaryDirectory() as d:
        fmt='pdf:impress_pdf_Export:{"UseLosslessCompression":{"type":"boolean","value":"true"},"ReduceImageResolution":{"type":"boolean","value":"false"}}'
        subprocess.run(['soffice','-env:UserInstallation='+Path(d).as_uri(),'--headless','--convert-to',fmt,'--outdir',str(root),str(root/(n+'.pptx'))],check=True)

def spatial(x,y,w,tag=True):
    picture(x,y,w)
    anchors=json.loads((root/'anchors.json').read_text())
    def at(k,dx=0,dy=0):
        u,v=anchors[k]
        return x+w*u+dx,y+w*v*1600/2350+dy
    f=w/221
    # An interrupted path stops one vehicle short of the barrier.
    for keys,c,width,dashed in [('fork branch turn s1',TEAL,1.45,False),
                                ('branch down s2',GREY,1.35,True),
                                ('b0 b1',BLUE,1.4,False),('b2 turn',BLUE,1.1,True)]:
        path([at(k) for k in keys.split()],c,width*f,keys!='b2 turn',dashed)
    dot(*at('branch'),4.5*f,TEAL,W,.5)
    if tag:
        for name,color,dx,dy in [('A',TEAL,-10,1),('B',BLUE,-8,-7),('C',BLUE,10,-4),('1',INK,-2,-11),('2',INK,-9,-8)]:
            dot(*at(name,dx*f,dy*f),13,color,W,.65,name)

def scene():
    start(164)
    title(3,195,'a   Joint service')
    title(230,250,'b   Station 1')
    spatial(0,11,222)
    x=lambda t:265+10.25*t
    for yy,name,col,tool in [(62,'A',TEAL,0),(103,'B',BLUE,1)]:
        dot(235,yy,14,col,t=name)
        skill(253,yy,tool,.91)
    for t in [0,5,6,13,18,22]:
        if t!=5:
            line(x(t),45,x(t),128,HAIR,.55,dash=True)
            line(x(t),128,x(t),132,GREY)
    line(x(0),128,x(22),128,GREY,.75)
    for t in (0,6,13,18,22):
        label(x(t),139,str(t),15,11,size=8.2)
    label((x(0)+x(22))/2,154,'Time (s)',70,12)
    def span(t,u,y,fill):tile(x(t),y-8,x(u)-x(t),16,fill)
    span(0,6,62,TEAL)
    span(6,18,62,T)
    for j in range(23):
        xi=x(6)+j*5.0
        line(xi,70,xi+10,54,'7BBDAF',.55)
    for t,u in [(0,5),(13,18)]:span(t,u,103,BLUE)
    span(5,13,103,A)
    for t in [5,13]:line(x(t),94,x(t),112,RUST,1.3)
    tile(x(18),54,41,57,INK)
    for lo,hi,y in [(0,6,62),(0,5,103),(13,18,103)]:
        label((x(lo)+x(hi))/2,y,'Travel',39,14,fg=W,size=8.3,b=True)
    label(x(9),103,'Blocked',55,14,fg=RUST,b=True)
    label(x(20),82.5,'Service',37,12,fg=W,size=8.2,b=True)
    path([(x(6),47),(x(6),42),(x(18),42),(x(18),47)],TEAL,1)
    label(x(12),32,'12 s on site',85,12,b=True,fg=TEAL)
    label(x(5)-2,85,'t = 5 s',30,10,fg=RUST,size=8,variable=True)
    save('fig1')

def allowed(x,y,yes,c=TEAL,chosen=False):
    dot(x,y,9,c if yes else W,c if yes else HAIR,.85)
    if not yes:line(x-3.15,y+3.15,x+3.15,y-3.15,GREY,.95)
    if chosen:dot(x,y,15,None,INK,1.15)
def matrix(x,y,vals,palette=(TEAL,BLUE)):
    for i,v in enumerate(vals):
        c=palette[i]
        write(tile(x+18*i-17,y-9,17,18,(T if c==TEAL else B) if v else G),
              str(v),9.3,c if v else GREY,True)

def masks():
    start(163)
    title(3,134,'a   Reservation graph')
    title(147,193,'b   Skill counts')
    title(359,145,'c   Actions for A')
    line(137,3,137,155,HAIR,.57)
    line(349,3,349,155,HAIR,.57)
    for y,t,role,col in [(36,'B',1,BLUE),(81,'A',0,TEAL),(126,'C',1,BLUE)]:
        skill(12,y,role,1)
        dot(36,y,17,col,t=t,size=9.2)
    # Two feasible destinations. The lower candidate becomes the next reservation.
    line(45,38,107,56,RUST,1.25,dash=True)
    line(45,124,107,107,BLUE,1.6)
    line(45,78,107,60,GREY,1.1)
    line(45,84,107,103,TEAL,2.4)
    for y,s in [(58,'1'),(105,'2')]:
        write(tile(107,y-9.5,19,19,INK),s,9.5,W,True)
    label(81,29,'Overdue',48,12,size=8.1,fg=RUST)
    label(82,134,'Reserved',48,12,size=8.1,fg=BLUE)
    label(81,81,'Idle',26,12,fg=TEAL,b=True)
    for x,t in [(166,'Reliable'),(224,'Idle pool'),(282,'Required')]:
        label(x,25,t,53,11,size=8.35,b=True)
        skill(x-8,39,0,.74)
        skill(x+9,39,1,.74)
    for y,num in [(58,0),(105,1)]:
        matrix(166,y,(0,num))
        matrix(282,y,(1,1))
        label(195,y,'+',16,13,size=11,b=True)
        symbol=TEAL if num else RUST
        path([(250,y-4),(256.5,y-1.5),(250,y+1)],symbol,.95)
        line(250,y+3.5,256.5,y+3.5,symbol,.95)
        if not num:line(250,y+5,256,y-5,RUST,.9)
        label(325,y,'Ready' if num else 'Short',40,12,b=True,fg=TEAL if num else RUST)
    tile(206,48,37,67,'F0F8F5')
    matrix(224,81.5,(1,0))
    for y in [58,105]:line(218,y,230,y,'80B8AA',1.0)
    for x in [215.5,232.5]:
        line(x,58,x,70,'80B8AA',.85)
        line(x,93,x,105,'80B8AA',.85)
    line(148,125,339,125,HAIR,.6)
    label(178,142,'A reserves 2',62,12,fg=TEAL,b=True)
    matrix(244,142,(0,1))
    line(267,142,285,142,TEAL,1.15,True)
    matrix(309,142,(1,1))
    for x,k in [(423,'Wait'),(456,'1'),(489,'2')]:
        label(x,35,k,30,12,b=True)
    for y,k,ok in [(58,'Strict',False),(87,'Permissive',True)]:
        label(382,y,k,54,13,b=True,size=8.45,align='left')
        for i,v in enumerate([False,ok,True]):
            allowed(423+33*i,y,v,chosen=(i==2 and not ok))
    line(359,105,504,105,HAIR,.6)
    label(431,118,'If neither team is ready',140,12,fg=GREY,size=8.2)
    label(382,142,'Both',54,13,b=True,size=8.45,align='left')
    for x in [423,456,489]:allowed(x,142,True,BLUE)
    save('fig2')

def tokens(x,y,colors,dy=12,dx=5):
    return group([tile(x+i*dx,y,dx-.75,dy,c) for i,c in enumerate(colors)],'Feature strip')

def heads(x,y,c,light):
    colors=[light,c,light,HAIR,light,c,c,light,HAIR]
    back=[tile(x-10+i*2,y-10-i*2,20,20,W,HAIR,.5) for i in [2,1,0]]
    for i,col in enumerate(colors):
        back.append(tile(x-9+6*(i%3),y-9+6*(i//3),5.6,5.6,col))
    return group(back,'Multi-head attention')
def gate_ff(x,y,col,lt):
    for h in [-7,7]:
        line(x-20,y,x-11,y+h,col,.8)
        line(x-1,y+h,x+8,y,col,.8)
        tile(x-12,y+h-3.6,11,7.2,lt,col,.6)
    line(x-10,y-5,x-7,y-5,col,1)
    line(x-7,y-5,x-4,y-9,col,1)
    dot(x+11,y,10,W,col,.85)
    line(x+9,y-2,x+13,y+2,col,1)
    line(x+9,y+2,x+13,y-2,col,1)
    line(x+16,y,x+22,y,col,.85)
def encoder():
    start(195)
    title(3,116,'a   Actor input')
    title(126,204,'b   Heterogeneous attention')
    title(357,149,'c   Masked pointers')
    upper,lower=52,139
    tile(122,19,226,153,'F6F9FC')
    label(236,30,'2 layers     ·     8 heads     ·     width 128',215,12,b=True,size=8.3)
    # Focal state and dense relation features
    label(40,26,'Robot · 20 features',78,12,b=True,fg=BLUE,size=8.15)
    label(40,158,'Task · 18 features',78,12,b=True,fg=TEAL,size=8.15)
    nodes=[15,42,69]
    for i,x in enumerate(nodes):
        for j,u in enumerate(nodes):
            line(x,upper,u,lower,TEAL if i==0 and j!=0 else HAIR,1.45 if i==0 and j!=0 else .52)
    path([(15,upper),(15,38),(69,38),(69,upper)],BLUE,.85)
    line(15,upper,69,upper,BLUE,.85)
    for i,x in enumerate(nodes):
        dot(x,upper,16,BLUE,t='ABC'[i])
        write(tile(x-8,lower-8,16,16,TEAL if i else GREY),str(i),8.4,W,True)
    dot(15,upper,20,None,TEAL,1.2)
    tile(6,79,71,34,W)
    label(42,85,'Cross edges',66,12,b=True,size=8.1)
    tokens(11,92,[B]*6+[VIO]*2+[TEAL]*6,7,4.5)
    label(42,106,'6   +   2   +   6',68,12,size=8)
    for yy,c,lt in [(upper,BLUE,B),(lower,TEAL,T)]:
        for k in range(3):
            tokens(90,yy-12+8.5*k,[lt,c,lt,lt,c] if k!=1 else [c,lt,c,lt,lt],7.6,4.3)
        line(79,yy,87,yy,c,.9,True)
        line(114,yy,130,yy,c,1.0,True)
    label(99,94,'Linear',42,12,fg=GREY,size=8)
    # Parallel reads use the same two intermediate tensors
    for y,c,lt,other,sign in [(upper,BLUE,B,lower,1),(lower,TEAL,T,upper,-1)]:
        heads(145,y,c,lt)
        line(161,y,213,y,c,1.0,True)
        dot(177,y,4.6,c)
        line(177,y,216,other-11*sign,c,1.1,True)
        heads(228,y,c,lt)
        line(244,y,268,y,c,1.0,True)
        gate_ff(288,y,c,lt)
        line(310,y,324,y,c,.95,True)
        tokens(327,y-11,[c,lt,c],22,4.4)
        line(342,y,398,y,c,1,True)
    label(145,77,'Self',36,12,b=True,size=8.15)
    label(145,113,'Self',36,12,b=True,size=8.15)
    for y,s in [(77,'A reads T'),(113,'T reads A')]:
        label(237,y,s,51,12,b=True,size=8.15)
    for y in [77,113]:
        label(289,y,'SwiGLU',44,12,b=True,size=8.15)
    label(146,94,'AA bias  (4)',58,12,size=8,fg=GREY)
    label(281,94,'Cross bias  (14)',77,12,size=8,fg=VIO)
    # Focal readout and mean pools
    for y,sgn in [(upper,1),(lower,-1)]:
        dot(364,y,4,INK)
        line(364,y,364,95-14*sgn,INK,.95,True)
    for k,col in enumerate([TEAL,BLUE,'5B92C1']):
        tokens(353,85+7*k,[col]*5,6.4,5)
    label(407,95,'Context',48,12,b=True)
    for y,sgn in [(upper,-1),(lower,1)]:
        path([(379,95+sgn*4),(410,95+sgn*26),(410,y-10*sgn)],INK,1,True)
        dot(410,y,16,W,INK,1,t='·',size=14,fg=INK)
        line(421,y,435,y,INK,.95,True)
    label(470,29,'Query',65,12,b=True,fg=BLUE)
    label(470,116,'Task',65,12,b=True,fg=TEAL)
    for j,k in enumerate(['0','A','B','C']):
        x=443+17*j
        dot(x,upper,13,B if j not in (1,3) else G,BLUE if j not in (1,3) else HAIR,.6,t=k,fg=BLUE if j not in (1,3) else GREY,size=8.1)
        if j in (1,3):line(x-5,upper+5,x+5,upper-5,RUST,1.05)
    for j,k in enumerate(['0','1','2']):
        x=450+19*j
        write(tile(x-7,lower-7,14,14,TEAL if j==2 else G),k,8.4,W if j==2 else GREY,True)
        if j!=2:line(x-6,lower+6,x+6,lower-6,RUST,1)
    label(463,73,'Budget + belief',84,12,size=8.15,fg=GREY)
    label(466,159,'Focal edge',76,12,size=8.15,fg=GREY)
    # Optional reduction is shown for a separate larger graph.
    label(48,184,'Optional shortlist',90,12,b=True,size=8.45,align='left')
    for i in range(12):
        tile(98+9*i,180,7,8,GREY if i==0 else (TEAL if i in (1,4,6,9) else HAIR))
    line(212,184,237,184,TEAL,1.1,True)
    for i in range(5):tile(243+9*i,180,7,8,TEAL if i else GREY)
    label(347,184,'K tasks + slot 0',107,12,size=8.35,variable=True)
    label(454,184,'Original slot order',103,12,size=8.35,fg=GREY)
    save('fig3')

def abstract():
    with gzip.open(root.parent/'analysis/missions.csv.gz','rt') as file:
        rows=[r for r in csv.DictReader(file) if r['suite']=='blind_scale' and r['N']=='150' and r['M']=='500']
    def mean(rank='',model='tgsr_mixed_strict'):
        records=[r for r in rows if r['model']==model and r['rank']==rank and r['k']==('16' if rank else '')]
        assert len(records)==(100 if model!='pcfa' else 20)
        assert len({r['mission'] for r in records})==20
        return statistics.mean(float(r['wt']) for r in records)
    values=[mean(),mean('cosy_rate'),mean('eta')]
    ref=mean(model='pcfa')
    start(204)
    label(255,13,'Coalition readiness in multi-robot rendezvous',490,24,size=15.5,b=True)
    line(8,28,502,28,HAIR,.7)
    spatial(0,35,185,False)
    skill(48,166,0,1.30)
    label(65,166,'+',12,14,b=True,size=11)
    skill(82,166,1,1.30)
    line(98,166,117,166,TEAL,1.45,True)
    write(tile(123,157,18,18,INK),'1',10,W,True)
    label(91,190,'Two skills, one station',174,17,size=10.3,b=True)
    label(246,44,'Strict policy',112,16,size=10.6,b=True)
    label(408,44,'Completions in 120 s',172,16,size=10.6,b=True)
    X=lambda n:323+(n-225)*1.46
    for tick in (240,280,320):
        line(X(tick),64,X(tick),163,G,1.2)
        label(X(tick),172,str(tick),25,12,size=9)
    line(X(229),163,X(344),163,GREY,.8)
    line(X(ref),67,X(ref),161,GREY,.95,dash=True)
    label(X(ref),58,'PCFA',50,12,size=8.7,b=True,fg=GREY)
    for i,(name,c,v) in enumerate(zip(('Full','Rate','ETA'),(INK,BLUE,TEAL),values)):
        y=77+34*i
        label(201,y,name,36,13,b=True,fg=c,size=10,align='right')
        line(311,y,X(345),y,HAIR,.55)
        for j in range(25):
            use=i==0 or j not in ((1,3,8,11,12,16,17,24) if i==1 else (3,5,9,12,13,15,19,23))
            tile(228+j*3.05,y-7,2.45,14,GREY if j==0 else (c if use else G))
        if i==0:dot(X(v),y,9,c,W,.9)
        elif i==1:tile(X(v)-4.6,y-4.6,9.2,9.2,c,W,.8)
        else:tile(X(v)-5.7,y-5.7,11.4,11.4,c,W,.8,Shape.DIAMOND)
        label(X(v)+27,y-7,f'{v:.2f}',42,14,size=9.6,fg=c,b=True)
    path([(306,104),(310,104),(310,152),(306,152)],TEAL,1.15)
    label(247,174,'K = 16',110,15,fg=TEAL,b=True,size=9.8,variable=True)
    label(349,192,'150 robots    ·    500 tasks    ·    20 simulated missions',310,15,b=True,size=9.5)
    save('graphical_abstract')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--only',choices=('fig1','fig2','fig3','graphical_abstract'))
    args=p.parse_args()
    for name,draw in zip(('fig1','fig2','fig3','graphical_abstract'),(scene,masks,encoder,abstract)):
        if args.only is None or args.only==name:draw()
