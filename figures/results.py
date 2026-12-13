"""Publication figures from the numeric release. No simulators or checkpoints required."""
from pathlib import Path
import sys, json, argparse
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'analysis'))
from paired import S,U,H,P,sub,pair,ci,x,np,pd
arg=argparse.ArgumentParser()
arg.add_argument('--data',type=Path,default=root.parent/'data')
arg.add_argument('--out',type=Path,default=root)
args=arg.parse_args()
args.out.mkdir(exist_ok=True,parents=True)
def read(s):return json.loads((args.data/'analysis'/(s+'.json')).read_text())
ink='#19334C';teal='#007769';blue='#275FA5';rust='#BA521D';grey='#60778B';purple='#78448A'
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':8,'axes.spines.right':False,
 'axes.spines.top':False,'axes.labelcolor':ink,'text.color':ink,'axes.edgecolor':grey,'axes.linewidth':.6,
 'xtick.labelsize':7.5,'ytick.labelsize':7.5,'xtick.color':ink,'ytick.color':ink,'xtick.major.width':.5,
 'ytick.major.width':.5,'xtick.major.size':2.5,'ytick.major.size':2.5,'legend.fontsize':7.6,'legend.frameon':False,
 'axes.titleweight':'bold','axes.titlesize':8.7,'lines.linewidth':1.35,'lines.markersize':4,'savefig.dpi':300})
def panels(n,titles,height=2.32,widths=None,left=.071,right=.98,top=.78,bottom=.215,gap=.44):
    global fig
    fig,ax=plt.subplots(1,n,figsize=(7.12,height),gridspec_kw={'width_ratios':widths or [1]*n})
    fig.subplots_adjust(left=left,right=right,bottom=bottom,top=top,wspace=gap)
    for tag,a,t in zip('abcde',ax,titles):
        a.set_title(tag+'   '+t,loc='left',pad=7)
        a.set_axisbelow(True);a.grid(axis='y',color='#DEE7EB',linewidth=.45)
    return ax
def save(i):
    fig.canvas.draw()
    z=fig.get_tightbbox(fig.canvas.get_renderer())
    if z.x0 < 0 or z.y0 < 0 or z.x1>fig.get_figwidth() or z.y1>fig.get_figheight():
        print('outside',i,z.extents,fig.get_size_inches())
    fig.savefig(args.out/f'fig{i}.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
def curve(a,v,y,l,c,m,ls='-'):
    a.plot(v,y,label=l,c=c,marker=m,ls=ls,mec='white',mew=.45)
def legend(a,n,at=.997):
    fig.legend(*a.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,at),ncol=n,columnspacing=1.7,handletextpad=.55,borderaxespad=0)
def forest(a,rows,names,colors,unit):
    a.grid(False);a.grid(axis='x',lw=.45,c='#DEE7EB')
    a.axvline(0,color=grey,lw=.8,ls='--');a.spines['left'].set_visible(False)
    for i,(y,lo,hi) in enumerate(rows):
        a.plot([lo,hi],[i,i],color=colors[i],lw=1.45)
        a.plot(y,i,['o','s','^','D','P','v'][i],color=colors[i],ms=5.7,mew=.5,mec='white')
    a.set_yticks(range(len(rows)),names);a.set_ylim(len(rows)-.48,-.52);a.tick_params(axis='y',length=0)
    a.margins(x=.1);a.set_xlabel(unit)
# Pool decision counts within each training block. Curves with exactly zero rates share one line.
train=read('training_block_summary')
a,b,c=panels(3,['Free waiting','Penalty strength','Strict minus permissive'],2.26,[1,1,1.16],gap=.57,left=.087,top=.845)
for ax,series in [(a,[('vsr_masked_h','Hidden',rust,'s'),('vsr_obs_h','Observed',blue,'o')]),(b,[('softpen_02_h','0.2',rust,'s'),('softpen_10_h','1.0',blue,'^'),('softpen_50_h','5.0',purple,'D')])]:
    for name,lab,col,mark in series+[(H,'Hard',teal,'o')]:
        rows=[r['blocks'] for r in train if r['model']==name]
        rates=[100*sum(z['ready_stay'] for z in group)/sum(z['ready_turns'] for z in group) for group in zip(*rows)]
        curve(ax,range(24,241,24),rates,lab,col,mark,'--' if mark=='s' else '-')
    ax.set_xticks([24,96,168,240]);ax.set_xlabel('Update');ax.legend(handlelength=1.35,labelspacing=.32,loc='upper right',fontsize=7)
    ax.set_ylim(-1 if ax is b else -2,26 if ax is b else 78)
    if ax is a:ax.legend(handlelength=1.35,labelspacing=.25,loc='upper left',fontsize=7)
a.set_ylabel('Waiting when ready (%)')
cases=[('MA-AT',.45),('SA-AT',.45),('SA-BT',.45),('MA-AT',.65)]
deltas=[]
for family,p in cases:
    part=sub(family=family,p=p,mode='makespan')
    deltas.append(ci(pair(sub(part,model=S),sub(part,model=U),'time')))
forest(c,deltas,['MA-AT','SA-AT','SA-BT','Shift'],[teal]*4,'Capped time difference (s)')
save(4)
# Fixed K alternatives with the same policy weights.
a,b,c=panels(3,['Blind throughput','Same-state probe','Decision latency'],2.52,[1.23,1,1],top=.79,bottom=.23,gap=.45,left=.077)
probe=pd.DataFrame([dict(r,model=p['spec']['model'],n=p['spec']['n']) for p in read('probe_summary') for r in p['result']])
ns=[10,25,50,100,150]
for j,(rank,lab,col,mark) in enumerate([('eta','Arrival',teal,'o'),('cosy_rate','Rate',rust,'s')]):
    for i,n in enumerate(ns):
        z=sub(suite='blind_scale',N=n,model=U)
        mid,lo,hi=ci(pair(sub(z,rank=rank),sub(z,rank=None),'wt'))
        a.errorbar(i+.13*(2*j-1),mid,yerr=[[mid-lo],[hi-mid]],fmt=mark,color=col,ms=4,capsize=1.8,label=lab if not i else None)
a.axhline(0,c=grey,lw=.75,ls='--');a.set_ylabel('Tasks gained over full')
a.margins(y=.13)
for itf,lab,col,mark in [('Full','Full',grey,'^'),('Top-K (eta)','Arrival',teal,'o'),('Top-K (cosy_rate)','Rate',rust,'s')]:
    g=sub(probe,model=U,layer=1,interface=itf).groupby('n').max_legal_prob.mean()
    curve(b,range(5),100*g.loc[ns],lab,col,mark,'-')
b.set_ylabel('Peak legal attention (%)');legend(b,3)
for itf,col,m in [('Full',grey,'^'),('Top-K',teal,'o')]:
    for dev,ls in [('cpu','-'),('cuda:0','--')]:
        r=sorted([t for t in read('latency_pooled') if t['device']==dev and t['interface']==itf],key=lambda t:t['n'])
        curve(c,range(5),[v['total_ms']['p95_ms'] for v in r],'',col,m,ls)
c.set_ylabel('95th percentile (ms)')
c.legend([Line2D([],[],ls=l,c=ink) for l in ['-','--']],['CPU','GPU'],loc='upper left',handlelength=1.7)
for ax in (a,b,c):ax.set_xticks(range(5),ns);ax.set_xlabel('Robots');ax.margins(x=.11)
save(5)
a,b,c=panels(3,['One severe closure','Return time','Messages sent'],height=2.34,top=.766,bottom=.215,gap=.44,left=.08)
u=np.linspace(0,95,381);w=np.maximum(25-u,0)+33.5*np.exp(-np.maximum(u-25,0)/20)
a.plot(u,w,c=teal);a.axhline(24,c=rust,ls='--',lw=.9);a.text(40,27,'Bypass 24 s',color=rust,fontsize=7.3)
a.fill_between(u,24,w,where=w>24,color=teal,alpha=.12)
a.plot([15,45],[43.5,33.5/np.e],'o',c=ink,ms=4)
a.set_ylabel('Added cost (s)');a.set_xlabel('Arrival lag (s)');a.set_ylim(0,64)
for pr,lab,col,m,ls in [('critical','Critical / hard',grey,'^',':'),('learned_hard','Learned / hard',purple,'D','--'),('learned_soft','Learned / soft',rust,'s','-.'),('severe','Severe / soft',teal,'o','-')]:
    g=sub(suite='budget',model=U,protocol=pr).groupby('budget')
    for ax,k in [(b,'time'),(c,'sent')]:
        val=g[k].mean();curve(ax,val.index,val,lab,col,m,ls);ax.set_xticks(val.index);ax.set_xlabel('Slot budget')
b.set_ylabel('Capped time (s)');c.set_ylabel('Mean slots used');legend(b,4)
save(6)
a,b=panels(2,['Strict policy, one point per mission','Five scheduling policies'],height=2.62,top=.80,bottom=.204,widths=[1.1,1],gap=.4,left=.094)
colors=[teal,blue,purple,rust,grey]
times=[]
for model in (S,U,'h1_cosy_m','syncrev_m',P):
    d=sub(suite='fusion',model=model)
    l,r=sub(d,protocol='severe'),sub(d,protocol='passive')
    dt=pair(l,r,'time');dc=pair(l,r,'contacts')
    times.append(ci(dt))
    if model==S:
        for mask,lab,clr,m in [(dt<0,'Faster',teal,'o'),(dt==0,'Tied',grey,'D'),(dt>0,'Slower',rust,'^')]:
            a.scatter(dc[mask],dt[mask],label=f'{lab} ({sum(mask)})',c=clr,marker=m,s=16,ec='white',lw=.35)
a.axhline(0,c=ink,lw=.7,ls='--');a.set_xlabel('Change in secondary contacts');a.set_ylabel('Change in capped time (s)')
a.set_xlim(right=0);legend(a,3)
forest(b,times,['Strict','Permissive','H1-CoSy','Earlier actor','PCFA'],colors,'Change in capped time (s)')
save(7)
a,b,c,d=panels(4,['Contacts','Throughput','Contacts','Return time'],2.45,top=.78,bottom=.217,gap=.47,left=.09)
for ax,mode,k in [(a,'horizon','contacts'),(b,'horizon','wt'),(c,'makespan','contacts'),(d,'makespan','time')]:
    rows=[]
    for m in (S,U,P):
        v=sub(suite='shared',model=m,mode=mode,loss=0,noise=0)
        rows.append(ci(pair(sub(v,protocol='severe'),sub(v,protocol='passive'),k)))
    forest(ax,rows,['S','U','PCFA'] if ax in (a,c) else ['']*3,[teal,blue,grey],{'contacts':'Per mission','wt':'Weighted tasks','time':'Seconds'}[k])
    if k=='contacts':ax.set_xlim(-2,0.14)
for x1,x2,lab in [(.037,.492,'Horizon'),(.54,.988,'Return')]:
    fig.text((x1+x2)/2,.936,lab,ha='center',size=9,weight='bold')
    fig.add_artist(Line2D([x1,x2],[.909,.909],c='#A9C0CA',lw=.65,transform=fig.transFigure))
save(8)
