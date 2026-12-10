# Release adaptation: reconstruct figure from exported trace values.
"""Two editable views of the same audited time window. No torch or model imports."""
from evidence import *
from plots import canvas,export,ink,blue,slate,amber,W,Rectangle,Polygon,plt
from datetime import timedelta
import zipfile,xml.etree.ElementTree as ET
from matplotlib.patches import Circle
def trace():
    table = list(csv.DictReader((P/'editable/fig2_window.csv').open()))
    hist = [r for r in table if r['role']=='history']
    future = [r for r in table if r['role']=='forecast']
    def values(rows,key): return np.array([float(r[key]) for r in rows])
    q = values(list(csv.DictReader((P/'editable/fig2_Q.csv').open())), 'Q')
    return (values(hist,'wind'),values(hist,'load'),values(hist,'target'),
            values(hist,'residual'),values(future,'residual'),values(future,'target'),
            values(hist,'Q'),values(future,'Q'),q)

light='#EDF5FA'
rule='#AEBFCB'
def start():
    global fig,ax,svg,mx,root
    fig,ax=canvas(94)
    h=94*72/25.4
    svg=ET.Element('svg',xmlns='http://www.w3.org/2000/svg',width='174mm',height='94mm',viewBox=f'0 0 {W} {h}')
    mx=ET.Element('mxfile',host='app.diagrams.net')
    graph=ET.SubElement(ET.SubElement(mx,'diagram',name='A168'), 'mxGraphModel',pageWidth=str(W*2),pageHeight=str(h*2),grid='0',page='1')
    root=ET.SubElement(graph,'root')
    ET.SubElement(root,'mxCell',id='0')
    ET.SubElement(root,'mxCell',id='1',parent='0')
def vertex(x,y,w,h,style,value=''):
    n=ET.SubElement(root,'mxCell',id=str(len(root)),vertex='1',parent='1',style=style,value=value)
    ET.SubElement(n,'mxGeometry',x=str(x*2),y=str(y*2),width=str(w*2),height=str(h*2),**{'as':'geometry'})
def text(x,y,t,s=8,b=False,c=ink,align='middle'):
    ha={'middle':'center','start':'left','end':'right'}[align]
    a=ax.text(x,y,t,size=s,weight='bold' if b else 'normal',color=c,ha=ha,va='center',zorder=6)
    el=ET.SubElement(svg,'text',x=str(x),y=str(y+s*.345),fill=c,**{'font-family':'Arial','font-size':str(s),'text-anchor':align,'font-weight':'bold' if b else 'normal'})
    el.text=t
    w=a.get_window_extent(fig.canvas.get_renderer()).width*72/fig.dpi+4
    vertex(x-{'middle':w/2,'start':0,'end':w}[align],y-s*.7,w,s*1.4,f'text;html=0;align={ha};verticalAlign=middle;spacing=0;fontFamily=Arial;fontSize={2*s};fontColor={c};fontStyle={int(b)};strokeColor=none;fillColor=none;',t)
def rect(x,y,w,h,fc,ec='none',lw=.8,circle=False):
    kw=dict(facecolor=fc,edgecolor=ec,lw=lw,zorder=1)
    ax.add_patch(Circle((x+w/2,y+h/2),w/2,**kw) if circle else Rectangle((x,y),w,h,**kw))
    ET.SubElement(svg,'ellipse' if circle else 'rect',fill=fc,stroke=ec,**{'stroke-width':str(lw)},**(dict(cx=str(x+w/2),cy=str(y+h/2),rx=str(w/2),ry=str(w/2)) if circle else dict(x=str(x),y=str(y),width=str(w),height=str(h))))
    vertex(x,y,w,h,('ellipse;' if circle else 'rounded=0;')+f'fillColor={fc};strokeColor={ec};strokeWidth={2*lw};')
def path(points,c=ink,lw=.9,arrow=False):
    pts=np.array(points,float)
    ax.plot(*pts.T,color=c,lw=lw,solid_capstyle='round',solid_joinstyle='round',zorder=3)
    ET.SubElement(svg,'polyline',points=' '.join(f'{x:.3f},{y:.3f}' for x,y in pts),fill='none',stroke=c,**{'stroke-width':str(lw),'stroke-linejoin':'round','stroke-linecap':'round'})
    if arrow:
        v=pts[-1]-pts[-2]
        v/=np.linalg.norm(v)
        d=pts[-1]-4.5*v
        n=np.array([-v[1],v[0]])*2.4
        tri=[pts[-1],d+n,d-n]
        ax.add_patch(Polygon(tri,color=c,lw=0,zorder=4))
        ET.SubElement(svg,'polygon',fill=c,points=' '.join(f'{x},{y}' for x,y in tri))
    cell=ET.SubElement(root,'mxCell',id=str(len(root)),edge='1',parent='1',style=f'edgeStyle=none;rounded=0;strokeWidth={2*lw};strokeColor={c};endArrow={"block" if arrow else "none"};endSize=7;')
    g=ET.SubElement(cell,'mxGeometry',relative='1',**{'as':'geometry'})
    for p,k in zip([pts[0],pts[-1]],['sourcePoint','targetPoint']):ET.SubElement(g,'mxPoint',x=str(p[0]*2),y=str(p[1]*2),**{'as':k})
    if len(pts)>2:
        ar=ET.SubElement(g,'Array',**{'as':'points'})
        for x,y in pts[1:-1]:ET.SubElement(ar,'mxPoint',x=str(x*2),y=str(y*2))
def arr(*pts,c=ink):path(pts,c,1,True)
def curve(x,y,w,h,a,c=ink,lw=.91,limits=None):
    lo,hi=limits or (min(a),max(a))
    path(list(zip(np.linspace(x,x+w,len(a)),y+h*(hi-a)/(hi-lo))),c,lw)
def op(x,y,plus):
    rect(x-8,y-8,16,16,'white',blue,1.25,True)
    path([(x-3.6,y),(x+3.6,y)],blue,1.3)
    if plus:path([(x,y-3.6),(x,y+3.6)],blue,1.3)
def finish(name):
    export(fig,name)
    for doc,suffix in [(svg,'.svg'),(mx,'.drawio')]:
        ET.indent(doc)
        ET.ElementTree(doc).write(P/'editable'/(name+suffix),encoding='utf-8',xml_declaration=True)
    import shutil
    shutil.copyfile(P/'editable'/(name+'.svg'),P/'exports'/(name+'.svg'))
def divider(y):path([(7,y),(486,y)],rule,.6)
def heading(x,y,letter,title):
    text(x,y,letter,10,True,align='start')
    text(x+15,y,title,9,True,align='start')
def left(x,y,t,b=False,c=ink,s=7.7):text(x,y,t,s,b,c,'start')
def horizontal():
    start()
    heading(7,10,'a','Target-only cycle removal and restoration')
    text(486,10,'TimeXer  /  DE  /  seed 2024',7.5,False,slate,'end')
    left(9,32,'Historical inputs',True)
    left(9,44,'168 h × 2 channels')
    curve(90,22,77,12,load,slate,.8)
    curve(90,38,77,12,wind,amber,.8)
    left(172,28,'Load')
    left(172,44,'Wind')
    arr((201,36),(247,36),(247,61))
    left(261,30,'No cycle subtraction on covariates',False,slate,7.5)
    left(261,41,'Mixed by cross-variable backbones only',False,slate,7.2)
    for x,a,t,w,lim in [(9,y,'Price · 168 h',65,lim1),(121,res,'Residual',65,lim1),(308,fore,'Residual',65,lim2),(420,pred,'Forecast · 24 h',65,lim2)]:
        text(x+w/2,64,t,7.6,True)
        curve(x,73,w,25,a,ink,1,lim)
    for x1,x2 in [(76,88),(106,118),(189,201),(293,305),(376,388),(406,418)]:arr((x1,85),(x2,85))
    op(97,85,False)
    op(397,85,True)
    rect(202,62,90,46,'#F1F4F6',slate)
    text(247,78,'Backbone',8.5,True)
    text(247,92,'Norm./denorm. in b',7.3)
    rect(76,122,342,36,light)
    curve(157,127,179,25,q,blue,1)
    text(112,133,'Q [history]',8,True,blue)
    text(112,146,'168 entries',7.5)
    text(382,133,'Q [future]',8,True,blue)
    text(382,146,'24 entries',7.5)
    for x in (97,397):arr((x,122),(x,94),c=blue)
    text(247,116,'One learned weekly vector Q',8,True,blue)
    text(247,167,'Calendar index = 24 × weekday + hour     (Monday = 0,  Sunday = 6)',7.7)
    divider(177)
    heading(7,188,'b','Normalization & denormalization')
    heading(261,188,'c','What A168 inherits and changes')
    for yy,k,t in [(203,'Wrapper','TimeXer, iTransformer, PatchTST (CI)'),(219,'Native','CrossLinear (out-of-place norm/denorm)'),(235,'None','DLinear (CI), NBEATSx (identity scaler)')]:
        left(9,yy,k,True,ink,7.4)
        left(58,yy,t,False,ink,7.3)
    left(9,251,'CI = channel-independent (target history only)',False,slate,7.1)
    path([(247,184),(247,258)],rule,.6)
    left(262,204,'CycleNet RCF  (Lin et al., 2024)',True,ink,7.5)
    left(262,216,'Zero-initialized cycle, subtraction and add-back',False,ink,7.3)
    left(262,235,'A168 adaptation',True,blue,7.5)
    left(262,247,'Price only, calendar lookup, pre-norm/post-denorm',False,ink,7.3)
    finish('fig2_architecture')
def vertical():
    start()
    heading(7,10,'a','Remove the cycle')
    heading(181,10,'b','Predict the residual')
    heading(351,10,'c','Restore the cycle')
    for x,a,b,c1,c2,lim in [(10,res,y,'Input residual','Price history · 168 h',lim1),(353,fore,pred,'Output residual · 24 h','Price forecast · 24 h',lim2)]:
        text(x+64,29,c1,8,True)
        curve(x,39,129,35,a,ink,1.05,lim)
        text(x+64,191,c2,8,True)
        curve(x,149,129,32,b,ink,1.05,lim)
        if x>100:arr((x+64,78),(x+64,101))
        else:arr((x+64,101),(x+64,78))
        op(x+64,110,x>100)
        if x>100:arr((x+64,119),(x+64,145))
        else:arr((x+64,145),(x+64,119))
    rect(105,88,283,44,light)
    text(246.5,97,'Calendar lookup from one weekly vector Q',8,True,blue)
    qlim=(min(q),max(q))
    curve(119,106,133,20,qi,blue,.94,qlim)
    curve(327,106,47,20,qo,blue,1.1,qlim)
    text(272,115,'168 h',7.4,True,blue)
    text(310,115,'24 h',7.4,True,blue)
    arr((105,110),(83,110),c=blue)
    arr((388,110),(408,110),c=blue)
    rect(205,28,83,29,'#F1F4F6',slate)
    text(246.5,42,'Backbone',8.4,True)
    arr((142,53),(164,53),(164,39),(204,39))
    arr((289,42),(320,42),(320,53),(349,53))
    curve(163,64,57,15,load,slate,.85)
    curve(273,64,57,15,wind,amber,.85)
    text(181,59,'Load',7.4)
    text(311,59,'Wind',7.4)
    arr((222,72),(246.5,72),(246.5,58))
    path([(246.5,72),(271,72)])
    text(246.5,145,'Weekly Q with forecast hours shaded',8,True,blue)
    for i,d in enumerate('Mon Tue Wed Thu Fri Sat Sun'.split()):
        x=156+26*i
        if i in (4,5):
            xx=x+(5/24)*24 if i==4 else x
            rect(xx,154,19 if i==4 else 5,25,'#D6EAF6')
        curve(x,156,24,21,q[i*24:(i+1)*24],blue,.93,qlim)
        text(x+12,186,d,7.1)
    divider(203)
    left(8,215,'RCF',True)
    left(65,215,'Learn Q from zero, subtract the historical cycle and add the future cycle back.  (Lin et al., 2024)')
    left(8,230,'A168',True,blue)
    left(65,230,'Use 24 × weekday + hour to index 168 price weights. Remove the cycle before any instance normalization.')
    left(8,245,'Scaling',True)
    left(65,245,'Wrapper for TimeXer, iTransformer and PatchTST. Native for CrossLinear. None for DLinear and NBEATSx.')
    finish('fig2B_residuals')
if __name__=='__main__':
    wind,load,y,res,fore,pred,qi,qo,q=trace()
    lim1=(min(y.min(),res.min()),max(y.max(),res.max()))
    lim2=(min(fore.min(),pred.min()),max(fore.max(),pred.max()))
    horizontal()

