"""Render the quantitative panels. Inputs are mission records, archived training logs and fixed-ledger scores."""
import argparse, json, gzip, sys, shutil
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib import font_manager
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'analysis'))
from paired import S,U,H,P,sub,pair,ci,x,np,pd,avg,HERE
from contrasts import gaps,crossed,shortlist
from replay_summary import load
arg=argparse.ArgumentParser(description=__doc__)
arg.add_argument('--data',type=Path,default=root.parent/'data')
arg.add_argument('--out',type=Path,default=root)
arg.add_argument('--only',nargs='+',choices=['4','5','6','7','8','S1','S2'])
args=arg.parse_args()
args.out.mkdir(parents=True,exist_ok=True)
def read(s):
    p=args.data/'analysis'/s
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())

ink='#19354D';teal='#00796D';blue='#265DA6';rust='#BB501D';grey='#546D82';purple='#734889'
grid='#DAE4EB';white='#FFFFFF';light='#C2D3E0'
# Match the native slides. LibreOffice ships this family inside its macOS bundle.
office=shutil.which('soffice')
if office and sys.platform=='darwin':
    bundled=Path(office).resolve().parents[1]/'Resources/fonts/truetype'
    if not bundled.exists():
        bundled=Path('/Applications/LibreOffice.app/Contents/Resources/fonts/truetype')
    for path in sorted(bundled.glob('LiberationSans-*.ttf')):
        font_manager.fontManager.addfont(str(path))
font=next(t for t in ('Liberation Sans','Arial','DejaVu Sans') if t in {q.name for q in font_manager.fontManager.ttflist})
mpl.rcParams.update({'font.family':font,'pdf.fonttype':42,'font.size':8.6,'axes.spines.right':False,
 'axes.spines.top':False,'axes.labelcolor':ink,'text.color':ink,'axes.edgecolor':grey,'axes.linewidth':.62,
 'xtick.labelsize':7.8,'ytick.labelsize':7.8,'xtick.color':ink,'ytick.color':ink,'xtick.major.width':.56,
 'ytick.major.width':.56,'xtick.major.size':2.6,'ytick.major.size':2.6,'legend.fontsize':8.1,'legend.frameon':False,
 'axes.titleweight':'bold','axes.titlesize':9.2,'lines.linewidth':1.3,'lines.markersize':4.3,'savefig.dpi':420,
 'axes.labelpad':3,'hatch.linewidth':.42,'pdf.compression':8})
def sheet(h,small=False):
    return plt.figure(figsize=(3.46 if small else 7.12,h))
def axes(f,x,y,w,h,title=None,lines='y'):
    a=f.add_axes([x,y,w,h])
    a.set_axisbelow(True)
    if lines:a.grid(axis=lines,color=grid,lw=.47)
    if title:a.set_title(title,loc='left',pad=6.5)
    return a
def finish(f,key):
    f.canvas.draw()
    limits=f.get_tightbbox(f.canvas.get_renderer()).extents
    W,D=f.get_size_inches()
    print(key,'inches',W,D,'margins (pt)',(72*(np.array([0,0,W,D])-limits)*[-1,-1,1,1]).round(2),flush=True)
    assert limits[0]>=0 and limits[1]>=0 and limits[2]<=W and limits[3]<=D,(limits,W,D)
    for a in f.axes:
        for obj in [*a.lines,*a.collections]:
            if hasattr(obj,'get_data') and obj.get_transform()==a.transData:
                xx,yy=obj.get_data()
                for values,lim in [(xx,a.get_xlim()),(yy,a.get_ylim())]:
                    assert np.isfinite(values).all() and min(values)>=min(lim)-1e-8 and max(values)<=max(lim)+1e-8,(key,lim,min(values),max(values))
    f.savefig(args.out/f'fig{key}.pdf',metadata={'CreationDate':None,'ModDate':None})
    f.savefig(args.out/f'fig{key}.png')
    plt.close(f)

def handle(c,marker,name,hollow=False,ls='None'):
    return Line2D([],[],label=name,c=c,ls=ls,marker=marker,mfc=white if hollow else c,mew=.9 if hollow else .35,mec=c if hollow else white,ms=5)
def legend(f,items,x=.5,y=.995,n=None,gap=1.5):
    f.legend(handles=items,loc='upper center',bbox_to_anchor=(x,y),ncol=n or len(items),columnspacing=gap,
             handletextpad=.45,handlelength=1.55,borderaxespad=0,labelspacing=.35)
def hci(ax,y,vec,c,mark='o',hollow=False):
    m,lo,hi=vec
    assert lo<=m<=hi and lo>ax.get_xlim()[0] and hi<ax.get_xlim()[1],(vec,ax.get_xlim())
    ax.plot([lo,hi],[y,y],color=c,lw=1.2,solid_capstyle='round')
    ax.plot(m,y,marker=mark,color=c,mec=c if hollow else white,mew=.95 if hollow else .45,ms=4.9,mfc=white if hollow else c)
def vci(ax,x,vec,c,mark):
    m,lo,hi=vec
    assert lo<=m<=hi and lo>ax.get_ylim()[0] and hi<ax.get_ylim()[1],(vec,ax.get_ylim())
    ax.plot([x,x],[lo,hi],lw=1.12,c=c)
    ax.plot(x,m,marker=mark,color=c,ms=4.3,mec=white,mew=.35)
def forest(ax,names,lim,show=True,xticks=None):
    ax.set_xlim(*lim)
    ax.set_ylim(-.53,len(names)-.47)
    ax.set_yticks(range(len(names)),names[::-1] if show else ['']*len(names))
    if xticks is not None:ax.set_xticks(xticks)
    ax.tick_params(axis='y',length=0,pad=4)
    ax.spines['left'].set_visible(False)
    ax.axvline(0,c=grey,lw=.75,zorder=0)
    for y in np.arange(.5,len(names)-1,1):ax.axhline(y,c=grid,lw=.42,zorder=0)
def curve(ax,t,y,name,col,mark,ls='-'):
    ax.plot(t,y,label=name,c=col,marker=mark,ls=ls,mec=white,mew=.42)

def gate():
    f=sheet(1.91,True)
    a=axes(f,.155,.246,.818,.695)
    u=np.arange(0,75.001,.125)
    cost=lambda t:np.maximum(25-t,0)+33.5*np.exp(-np.maximum(t-25,0)/20)
    a.plot(u,cost(u),c=blue,lw=1.6)
    a.axhline(24,c=rust,ls=(0,(4,2)),lw=1.2)
    for t in [15,45]:
        a.plot(t,cost(t),marker='o',ms=5.8,mec=white,mew=.6,c=blue)
    a.text(73,27,'Bypass',ha='right',c=rust,fontsize=8.3,weight='bold')
    a.text(21,47,'Direct',c=blue,fontsize=8.3,weight='bold')
    a.set(xlim=(0,75),ylim=(0,62),xlabel='Time to gate from observation (s)',ylabel='Added cost (s)',xticks=np.arange(0,76,15),yticks=[0,15,30,45,60])
    finish(f,4)
def reversal():
    f=sheet(1.94)
    a=axes(f,.10,.248,.24,.494,'a   No delay',lines=None)
    b=axes(f,.39,.248,.24,.494,'b   Delay risk 0.45',lines=None)
    c=axes(f,.676,.248,.304,.494,'c   Change in gap',lines=None)
    names=['PCFA','U','H1-CoSy']
    for j,ax in enumerate([a,b,c]):
        forest(ax,names,(-25,21) if j<2 else (-41,23),j==0,[-20,-10,0,10,20] if j<2 else [-40,-20,0,20])
        ax.set_xlabel('S minus comparator (s)' if j<2 else 'Disrupted minus undisturbed (s)')
    for i,ref in enumerate([P,U,'h1_cosy_m']):
        y=2-i
        left,right=gaps(S,ref)
        for data,ax in [(left,a),(right,b)]:
            hci(ax,y,ci(data.mean(axis=1)),teal)
        d=right-left
        hci(c,y+.126,ci(d.mean(axis=1)),teal)
        hci(c,y-.126,[d.mean(),*crossed(d)],purple,'D',True)
    legend(f,[handle(teal,'o','Missions'),handle(purple,'D','Missions and training seeds',True)],y=.996)
    finish(f,5)
def scale():
    f=sheet(2.40)
    a=axes(f,.071,.20,.305,.57,'a   Initial choice (ETA, Rate)',lines=None)
    b=axes(f,.458,.20,.209,.57,'b   Completions')
    c=axes(f,.772,.20,.219,.57,'c   On-site wait')
    nlist=[10,25,50,100,150]
    scores=load()
    colors=[grey,rust,'#DCE5EC']
    for i,N in enumerate(nlist):
        for off,rank in [(-.187,'eta'),(.187,'cosy_rate')]:
            records=sub(scores,N=N,rank=rank)
            base=0
            for typ,color in zip(['dropped','switched','same'],colors):
                share=100*records[typ].mean()
                a.bar(i+off,share,width=.352,bottom=base,color=color,ec=white,lw=.2,
                      hatch='////' if typ=='switched' else None)
                base+=share
            assert abs(base-100)<1e-8
        for mod,offset,color,mark in [(S,-.205,teal,'o'),(U,0,blue,'s'),(H,.205,ink,'^')]:
            full,_,eta=shortlist(mod,N)
            assert full.index.equals(eta.index)
            for ax,col,limits in [(b,'wt',(-5,53)),(c,'awt',(-2.5,12.1))]:
                ax.set_ylim(*limits)
                d=(eta[col]-full[col]).groupby('mission').mean()
                vci(ax,i+offset,ci(d),color,mark)
    a.set(ylim=(0,100),yticks=[0,25,50,75,100],ylabel='Share of choices (%)')
    b.set_ylabel('Change in tasks')
    c.set_ylabel('Change (s / robot)')
    for ax in b,c:ax.axhline(0,lw=.72,c=grey,zorder=0)
    for ax in a,b,c:
        ax.set_xticks(range(5),nlist)
        ax.set_xlim(-.55,4.55)
        ax.set_xlabel('Robots')
    legend(f,[Patch(fc=col,ec=white,hatch='////' if i==1 else '',label=s) for i,(col,s) in enumerate(zip(colors,['Excluded','Switched','Unchanged']))],x=.205,y=.978,gap=.7)
    legend(f,[handle(col,m,k) for col,m,k in [(teal,'o','S'),(blue,'s','U'),(ink,'^','H*')]],x=.72,y=.978)
    finish(f,6)
def corridors():
    f=sheet(2.23)
    a=axes(f,.095,.22,.234,.635,'a   Paired missions')
    b=axes(f,.428,.22,.225,.635,'b   Fleet return')
    c=axes(f,.788,.22,.193,.635,'c   Time gaps',lines=None)
    group=sub(suite='fusion')
    v,p=[sub(group,model=S,protocol=t) for t in ['severe','passive']]
    X,Y=[pair(v,p,k) for k in ['contacts','time']]
    assert len(X)==100 and X.max()<0 and sum(Y<0)==84 and sum(Y>0)==15
    a.axhline(0,c=grey,lw=.8)
    for g,color,marker in [(Y<0,teal,'o'),(Y>0,rust,'^'),(Y==0,ink,'D')]:
        a.scatter(X[g],Y[g],s=12 if marker=='o' else 18,marker=marker,edgecolors=white if marker!='D' else color,
                  facecolors=color if marker!='D' else white,linewidths=.35 if marker!='D' else .95,zorder=3)
    a.set(xlim=(-36,1),ylim=(-152,55),xticks=[-30,-20,-10,0],xlabel='Change in contacts',ylabel='Change in time (s)')
    for r,col,name,ls in [(p,grey,'Passive','--'),(v,teal,'Severe / soft','-')]:
        events=np.sort(r.loc[r.success==1,'time'].to_numpy())
        assert len(r)==500 and events.max()<=360
        b.step(np.r_[0,events,360],100*np.r_[0,np.arange(1,len(events)+1),len(events)]/len(r),where='post',c=col,label=name,ls=ls,lw=1.43)
    b.set(xlim=(0,360),ylim=(0,100),xticks=[0,120,240,360],yticks=[0,25,50,75,100],xlabel='Time (s)',ylabel='Returned (%)')
    b.legend(loc='upper left',handlelength=1.5,borderpad=.18,handletextpad=.43,labelspacing=.25)
    forest(c,['S','U','H1-CoSy','Base','PCFA'],(-46,3),xticks=[-40,-20,0])
    for i,mod in enumerate([S,U,'h1_cosy_m','syncrev_m',P]):
        block=sub(group,model=mod)
        delta=pair(sub(block,protocol='severe'),sub(block,protocol='passive'),'time')
        hci(c,4-i,ci(delta),teal)
    c.set_xlabel('Change in time (s)')
    finish(f,7)

def dynamics():
    f=sheet(1.94)
    design=[(.083,'horizon','contacts','a   Horizon',(-2,.3),[-2,-1,0],'Contacts'),
            (.323,'horizon','wt','',(-2.3,3.5),[-2,0,2],'Weighted tasks'),
            (.593,'makespan','contacts','b   Return',(-2,.3),[-2,-1,0],'Contacts'),
            (.822,'makespan','time','',(-53,48),[-40,0,40],'Capped time (s)')]
    base=sub(stage='pybullet',suite='shared',loss=0,noise=0)
    for i,(l,mode,key,title,lim,ticks,unit) in enumerate(design):
        ax=axes(f,l,.244,.17,.49,title,lines=None)
        forest(ax,['S','U','PCFA'],lim,i%2==0,ticks)
        ax.set_xlabel(unit)
        for j,m in enumerate((S,U,P)):
            v,p=[sub(base,model=m,mode=mode,protocol=q) for q in ['severe','passive']]
            d=pair(v,p,key)
            assert len(d)==40
            y=2-j
            both=m!=P and key!='contacts'
            hci(ax,y+(.138 if both else 0),ci(d),teal)
            if both:
                fits=[block.pivot(index='mission',columns='train',values=key) for block in (v,p)]
                a=(fits[0]-fits[1]).to_numpy()
                np.testing.assert_allclose(a.mean(1),d,rtol=1e-12,atol=1e-12)
                hci(ax,y-.138,[d.mean(),*crossed(a)],purple,'D',True)
    legend(f,[handle(teal,'o','Missions'),handle(purple,'D','Missions and training seeds',True)],y=.995)
    finish(f,8)

def training():
    f=sheet(3.92)
    blocks=read('training_block_summary.json')
    records=read('training_curves.json.gz')
    t=np.arange(0,241,24)
    h=(H,'H*',teal,'o','-')
    series=[[('vsr_masked_h','Hidden',rust,'s','--'),('vsr_obs_h','Visible',blue,'^','-.'),h],
            [('softpen_02_h','0.2',rust,'s','--'),('softpen_10_h','1',blue,'^','-.'),
             ('softpen_50_h','5',purple,'D',':'),h],
            [(S,'S',teal,'o','-'),(U,'U',blue,'s','--')]]
    for i,models in enumerate(series):
        if i<2:
            upper=axes(f,[.085,.578][i],.628,.39,.292,['a   Readiness feature','b   Waiting penalty'][i])
            upper.set_ylabel('Wait if ready (%)')
            upper.set_ylim([(-3,81),(-1.3,27)][i])
            upper.set(xticks=[24,72,120,168,216,240],xlim=(15,249),xlabel='Update')
        lo=axes(f,[.079,.421,.768][i],.128,.22,.25,['c   Readiness feature','d   Waiting penalty','e   Mixed training'][i])
        lo.set(xlim=(-10,250),xticks=[0,60,120,180,240],xlabel='Update')
        lo.set_ylabel('Validation WT' if i<2 else 'Mixed score')
        if i<2:lo.set_ylim(0,24)
        for model,name,col,marker,ls in models:
            if i<2:
                runs=[r['blocks'] for r in blocks if r['model']==model]
                assert len(runs)==(5 if model==H else 3)
                assert all([b['last_update'] for b in run]==list(t[1:]) for run in runs)
                rates=[100*sum(z['ready_stay'] for z in g)/sum(z['ready_turns'] for z in g) for g in zip(*runs)]
                curve(upper,t[1:],rates,name,col,marker,ls)
            val=[r['validation'] for r in records if r['model']==model]
            assert all([z['step'] for z in v]==list(t) for v in val)
            values=np.array([[z['score'] for z in r] for r in val])
            assert len(values)==(5 if model in (H,U,S) else 3)
            y=values.mean(0)
            sd=values.std(0,ddof=1)
            if i<2:assert min(y-sd)>0 and max(y+sd)<24
            lo.fill_between(t,y-sd,y+sd,color=col,alpha=.125,lw=0)
            lo.plot(t,y,c=col,marker=marker,ls=ls,mec=white,mew=.35,ms=3.25,lw=1.06)
        if i<2:
            upper.legend(ncol=2,loc='upper left' if not i else 'upper right',borderpad=.13,
                         labelspacing=.25,columnspacing=.66,handletextpad=.25,handlelength=1.37)
        else:
            lo.legend([handle(z[2],z[3],z[1],ls=z[4]) for z in models],[z[1] for z in models],
                      ncol=2,loc='lower right',handlelength=1.36,borderpad=.2,columnspacing=.6,handletextpad=.25)
    finish(f,'S1')

def budgets():
    f=sheet(2.07)
    series=[('severe','Severe / soft',teal,'o','-'),('learned_hard','Learned / hard',blue,'s','--'),
            ('learned_soft','Learned / soft',rust,'^','-.')]
    legend(f,[handle(c,m,s,ls=l) for _,s,c,m,l in series],y=.997)
    budgets=[0,4,8,12,20]
    for i,model in enumerate([U,P]):
        for j,key in enumerate(['time','sent']):
            a=axes(f,[.072,.329,.579,.835][2*i+j],.231,.154,.493,
                   'abcd'[2*i+j]+'   '+('U' if i==0 else 'PCFA'))
            for protocol,name,col,mark,ls in series:
                rows=sub(suite='budget',model=model,protocol=protocol)
                y=[]
                for b in budgets:
                    v=sub(rows,budget=b)
                    z=v.groupby(['mission','train'],dropna=False)[key].mean().groupby('mission').mean()
                    assert len(z)==100 and (v.sent<=b).all()
                    y.append(z.mean())
                curve(a,budgets,y,name,col,mark,ls)
            a.set(xticks=budgets,xlim=(-1.0,21.0),ylim=[(264,337),(-.65,17.25)][j],
                  ylabel=['Capped time (s)','Slots used'][j])
            a.set_xlabel('Slot budget')
    finish(f,'S2')

if __name__=='__main__':
    print('Font',font)
    for key,call in zip(('4','5','6','7','8','S1','S2'),(gate,reversal,scale,corridors,dynamics,training,budgets)):
        if args.only is None or key in args.only:call()
