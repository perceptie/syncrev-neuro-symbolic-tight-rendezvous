"""Editable PowerPoint panels at final print width. Export through LibreOffice."""
from pathlib import Path
import json, subprocess, tempfile, math, csv, gzip, statistics
from pptx import Presentation
from pptx.util import Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR,PP_ALIGN,MSO_AUTO_SIZE
from pptx.enum.shapes import MSO_SHAPE,MSO_CONNECTOR
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.oxml.xmlchemy import OxmlElement
root=Path(__file__).resolve().parent
INK='19334C';TEAL='007769';BLUE='275FA5';RUST='BA521D';GREY='577184'
T='DCF2EB';B='E3EFFB';A='FFEDDA';G='EFF4F7';W='FFFFFF';HAIR='B2C6D1'
def rgb(c):return RGBColor.from_string(c)
def start(h):
    global ppt,slide
    ppt=Presentation();ppt.slide_width=Pt(510);ppt.slide_height=Pt(h)
    slide=ppt.slides.add_slide(ppt.slide_layouts[6])
def box(x,y,w,h,t='',bg=W,fg=INK,size=8.6,bold=False,edge=None,align='center',form=MSO_SHAPE.RECTANGLE):
    obj=slide.shapes.add_shape(form,Pt(x),Pt(y),Pt(w),Pt(h))
    obj.name=t or 'Background'
    obj.fill.solid();obj.fill.fore_color.rgb=rgb(bg)
    if edge:
        obj.line.color.rgb=rgb(edge);obj.line.width=Pt(.65)
    else:obj.line.fill.background()
    obj.shadow.inherit=False
    for ref in obj._element.xpath('.//a:effectRef'):ref.set('idx','0')
    if t:
        f=obj.text_frame;f.clear()
        f.margin_left=f.margin_right=f.margin_top=f.margin_bottom=0
        f.vertical_anchor=MSO_ANCHOR.MIDDLE;f.word_wrap=False;f.auto_size=MSO_AUTO_SIZE.NONE
        for i,row in enumerate(t.split('|')):
            p=f.add_paragraph() if i else f.paragraphs[0]
            p.alignment={'center':PP_ALIGN.CENTER,'left':PP_ALIGN.LEFT,'right':PP_ALIGN.RIGHT}[align]
            p.line_spacing=Pt(size*1.18);p.space_before=p.space_after=Pt(0)
            r=p.add_run();r.text=row;r.font.name='Arial';r.font.size=Pt(size);r.font.bold=bold;r.font.color.rgb=rgb(fg)
    return obj
def note(x,y,w,h,t,**opts):
    z=box(x,y,w,h,t,**opts);z.fill.background();return z
def line(x,y,X,Y,c=INK,w=.9,arrow=True,dash=False):
    s=slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,Pt(x),Pt(y),Pt(X),Pt(Y))
    for ref in s._element.xpath('.//a:effectRef'):ref.set('idx','0')
    s.line.color.rgb=rgb(c);s.line.width=Pt(w)
    if dash:s.line.dash_style=MSO_LINE_DASH_STYLE.DASH
    if arrow:
        e=OxmlElement('a:tailEnd');e.set('type','triangle');e.set('w','med');e.set('len','med')
        s.line._get_or_add_ln().append(e)
def route(pts,c=INK,dash=False):
    for i,(a,b) in enumerate(zip(pts,pts[1:])):line(*a,*b,c,arrow=i==len(pts)-2,dash=dash)
def heading(x,y,w,t):note(x,y,w,14,t,align='left',bold=True,size=9.6)
def picture(x,y,w):
    slide.shapes.add_picture(str(root/'station.png'),Pt(x),Pt(y),Pt(w))
def rectangle_ports(obj,extras):
    # Preserve normal rectangle sites 0..3 and add fractional side ports.
    # Custom paths use relative coordinates so slides remain resizable.
    from pptx.oxml import parse_xml
    sites=[('hc','t',16200000),('l','vc',10800000),('hc','b',5400000),('r','vc',0)]
    guides=''
    for j,(side,dy) in enumerate(extras):
        name='port'+str(j)
        guides+=f'<a:gd name="{name}" fmla="*/ h {int(dy)} {int(obj.height)}"/>'
        sites.append((side,name,0 if side=='r' else 10800000))
    cxns=''.join(f'<a:cxn ang="{a}"><a:pos x="{x}" y="{y}"/></a:cxn>' for x,y,a in sites)
    custom=parse_xml(f'''<a:custGeom xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
    <a:avLst/><a:gdLst>{guides}</a:gdLst><a:ahLst/><a:cxnLst>{cxns}</a:cxnLst>
    <a:rect l="l" t="t" r="r" b="b"/><a:pathLst><a:path w="100" h="100">
    <a:moveTo><a:pt x="0" y="0"/></a:moveTo><a:lnTo><a:pt x="100" y="0"/></a:lnTo>
    <a:lnTo><a:pt x="100" y="100"/></a:lnTo><a:lnTo><a:pt x="0" y="100"/></a:lnTo>
    <a:close/></a:path></a:pathLst></a:custGeom>''')
    props=obj._element.spPr
    props.replace(props.prstGeom,custom)
def save(n):
    extras={}
    # Anchor connectors that meet the middle of a module side.
    for conn in slide.shapes:
        if not hasattr(conn,'begin_connect'):continue
        for end in ('begin','end'):
            p=(getattr(conn,end+'_x'),getattr(conn,end+'_y'))
            for mod in slide.shapes:
                if not getattr(mod,'has_text_frame',False) or not mod.text:continue
                x,y,w,h=mod.left,mod.top,mod.width,mod.height
                pts=[(x+w/2,y),(x,y+h/2),(x+w/2,y+h),(x+w,y+h/2)]
                if p in pts:
                    getattr(conn,end+'_connect')(mod,pts.index(p))
                    break
                if n=='fig3' and p[0] in (x,x+w) and y<p[1]<y+h and mod.fill.type is not None:
                    side='l' if p[0]==x else 'r'
                    ports=extras.setdefault(mod.shape_id,(mod,[]))[1]
                    ports.append((side,p[1]-y))
                    atom=OxmlElement('a:'+('stCxn' if end=='begin' else 'endCxn'))
                    atom.set('id',str(mod.shape_id));atom.set('idx',str(3+len(ports)))
                    conn._element.xpath('./p:nvCxnSpPr/p:cNvCxnSpPr')[0].append(atom)
                    break
    for mod,ports in extras.values():rectangle_ports(mod,ports)
    ppt.save(root/(n+'.pptx'))
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(['soffice','-env:UserInstallation='+Path(d).as_uri(),'--headless','--convert-to','pdf:impress_pdf_Export:{"UseLosslessCompression":{"type":"boolean","value":"true"},"ReduceImageResolution":{"type":"boolean","value":"false"}}','--outdir',str(root),str(root/(n+'.pptx'))],check=True)
# Shared-time event tracks with a spatial cutaway
start(170)
picture(0,13,227)
heading(3,0,217,'a   A station needs a lift and a gripper')
heading(244,0,260,'b   Only the last arrival starts service')
for key,label,x,y,width,color in [('grip','B   Grip',4,45,46,BLUE),('lift','A   Lift',183,143,41,TEAL),('site','Fixture',182,42,43,INK),('gate','Gate',92,22,33,RUST)]:
    u,v=json.loads((root/'anchors.json').read_text())[key]
    line(x+width/2,y+7,227*u,13+153.225*v,color,.86,True)
    box(x,y,width,14,label,color,W,8,True)
line(235,18,235,158,HAIR,.6,False)
for j,(who,col,parts) in enumerate([('A',TEAL,[(0,6,'Travel',T),(6,18,'Wait for B',A),(18,22,'Work',TEAL)]),('B',BLUE,[(0,5,'Travel',B),(5,13,'Blocked',A),(13,18,'Travel',B),(18,22,'Work',TEAL)])]):
    y=53+38*j
    box(244,y+3,16,16,who,col,W,9,True,form=MSO_SHAPE.OVAL)
    for a,b,t,c in parts:box(268+10.6*a,y,(b-a)*10.6-.7,22,t,c,W if c==TEAL else (RUST if c==A else INK),8.15,True)
for a,t,dx in [(6,'A arrives',-31),(18,'B arrives',-32)]:
    x=268+10.6*a
    note(x+dx,26,63,14,t,bold=True,size=8.4)
    line(x,42,x,128,GREY,.75,False,True)
line(268,126,504,126,INK,.7,True)
for i in (0,5,10,15,18,22):
    x=268+10.6*i
    line(x,126,x,130,INK,.6,False);note(x-8,130,16,12,str(i),size=8)
note(295,146,180,14,'Time since dispatch (s)',size=8.6)
save('fig1')
# Framework with an explicit recovery bypass and route updates
start(156)
for x,w,t in [(2,103,'a   Observe'),(122,113,'b   Test readiness'),(253,119,'c   Select a task'),(393,116,'d   Travel and revise')]:heading(x,0,w,t)
for x,w,t,bg,col in [(2,99,'Public ledger|Local observations',G,INK),(122,108,'Skill deficits|Arrival estimates',T,TEAL),(253,116,'Graph policy|Masked task choice',B,BLUE),(393,114,'Update commitment|Plan a route',T,TEAL)]:
    box(x,48,w,32,t,bg,col,8.7,True,col)
for x,X in [(101,122),(230,253),(369,393)]:
    box(x+2.5,58,X-x-5,12,'',INK,form=MSO_SHAPE.RIGHT_ARROW)
box(122,19,247,17,'Stalled team     →     lock one task and dispatch suppliers',A,RUST,8.35,True)
route([(51.5,48),(51.5,27.5),(122,27.5)],RUST)
route([(369,27.5),(450,27.5),(450,48)],RUST)
box(18,97,83,24,'Closure report',A,RUST,8.3,True)
box(122,97,108,24,'Send if severe',A,RUST,8.3,True)
box(253,97,116,24,'Price delay at arrival',A,RUST,8.3,True)
line(101,109,122,109,RUST);line(230,109,253,109,RUST)
route([(369,109),(450,109),(450,80)],RUST)
note(114,80,121,15,'Legal actions',size=7.9,fg=TEAL)
note(241,80,138,15,'Prioritize, then score',size=7.9,fg=BLUE)
route([(482,80),(482,139),(7,139),(7,87),(51.5,87),(51.5,80)],GREY,True)
box(131,131,316,16,'Next turn sees revised reservations, arrivals and releases',W,GREY,8.4,True)
save('fig2')
# Two token banks and two simultaneous cross-attention operations
start(161)
for x,w,t in [(2,95,'a   Input tokens'),(113,187,'b   Heterogeneous layer  × 2'),(318,187,'c   Focal decision')]:heading(x,1,w,t)
for y,t,bg,col in [(29,'Robots   ·   20',B,BLUE),(91,'Tasks   ·   18',T,TEAL)]:
    note(3,y,88,13,t,bold=True,fg=col)
    for i in range(5):box(8+16*i,y+17,12,13,'',bg if i else col,edge=col)
    line(87,y+21,112,y+21)
note(0,123,97,12,'Includes STAY',size=7.8,fg=TEAL)
for y,lab,lab2,bg,col in [(35,'Robot self|attention','Read tasks',B,BLUE),(97,'Task self|attention','Read robots',T,TEAL)]:
    box(112,y,57,30,lab,bg,col,8.1,True,col)
    box(192,y,65,30,lab2,bg,col,8.2,True,col)
    box(273,y,39,30,'Feed|forward',G,INK,8.1,True,HAIR)
    line(169,y+15,192,y+15);line(257,y+15,273,y+15)
    line(312,y+15,330,y+15)
line(169,57,192,104,BLUE,.85);line(169,104,192,57,TEAL,.85)
note(99,17,85,14,'4 edge features',fg=BLUE,size=7.8)
note(188,68,118,19,'14 features per|robot–task edge',size=7.8,fg=GREY)
box(330,35,64,92,'Focal robot|+|Mean robot|+|Mean task',G,INK,8.3,True,HAIR)
for y,t,col,bg in [(35,'Task pointer|Legal tasks / STAY',TEAL,T),(97,'Query pointer|Peer / no query',BLUE,B)]:
    line(394,y+15,411,y+15)
    box(411,y,97,30,t,bg,col,8.25,True,col)
note(410,69,98,22,'Apply action masks|to output scores',size=7.85,fg=GREY)
line(3,139,507,139,HAIR,.6,False)
note(3,142,504,15,'Training only     •     A privileged critic estimates team value from the simulator state.',fg=GREY,size=8.4)
save('fig3')
# Teaser with an empirical comparison, separate from the illustration
start(201)
heading(5,0,500,'Learning when to commit in multi-robot rendezvous under uncertain arrivals')
line(4,19,506,19,HAIR,.6,False)
picture(0,39,177)
for x,t,w in [(6,'Rendezvous',147),(193,'Strict dispatch',126),(337,'Simulated throughput',166)]:
    note(x,24,w,16,t,align='left',bold=True,size=10)
note(2,160,176,26,'A lift and a gripper must|reach the same station.',size=9.6)
box(190,49,128,28,'Can I join a ready team?',G,INK,9,True,HAIR)
for y,t,bg,col in [(96,'Yes    Choose a ready task',T,TEAL),(142,'No    Keep waiting legal',A,RUST)]:
    box(188,y,132,26,t,bg,col,8.8,True)
route([(254,77),(254,96)],TEAL)
route([(190,63),(184,63),(184,155),(188,155)],RUST)
line(328,28,328,185,HAIR,.65,False)
note(337,44,169,15,'150 robots, 500 tasks, 120 s',size=9)
with gzip.open(root.parent/'analysis'/'missions.csv.gz','rt') as f:
    rows=[r for r in csv.DictReader(f) if r['suite']=='blind_scale' and r['N']=='150' and r['model']=='tgsr_mixed_strict']
for i,(lab,rank,col) in enumerate([('Full graph','',GREY),('16 by rate','cosy_rate',RUST),('16 by arrival','eta',TEAL)]):
    a=statistics.mean(float(r['wt']) for r in rows if r['rank']==rank)
    y=64+32*i
    note(339,y,159,12,lab,align='left',size=8.7)
    box(339,y+14,a*.415,10,'',col)
    note(343+a*.415,y+12,40,13,f'{a:.2f}',fg=col,align='left',bold=True,size=8.2)
note(331,160,178,26,'Same actor, different shortlists|Mean tasks over 20 missions',size=8.4)
save('graphical_abstract')
