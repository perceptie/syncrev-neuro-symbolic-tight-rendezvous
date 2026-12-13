"""Generate the manuscript's numerical tables from the public records."""
from paired import *
import json,argparse
p=argparse.ArgumentParser()
p.add_argument('--out',type=Path,default=Path('tables'))
p.add_argument('--data',type=Path,default=HERE.parent/'data')
args=p.parse_args()
args.out.mkdir(parents=True,exist_ok=True)
def table(name,caption,head,rows,notes='',align=None,gap=5,small=False):
    n=len(rows[0])
    for r in rows:assert len(r)==n
    align=align or 'l'+'r'*(n-1)
    env='table' if small else 'table*'
    doc=[r'\begin{'+env+r'}[t]\centering',r'\caption{'+caption+r'}\label{tab:'+name+'}',r'\footnotesize\setlength{\tabcolsep}{'+str(gap)+r'pt}',r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}'+align+r'@{}}\toprule',head+r'\\\midrule']
    for row in rows:doc.append(' & '.join(row)+r' \\')
    doc.append(r'\bottomrule\end{tabular*}')
    if notes:doc.append(r'\par\smallskip\raggedright '+notes+r'\par')
    doc.append(r'\end{'+env+'}')
    (args.out/(name+'.tex')).write_text('\n'.join(doc)+'\n')
def v(a):return f'{a:.2f}'
def ret(a):return f'{100*a.success.mean():.1f}'
def val(a,k):return v(a[k].mean())
def sd(a,k):
    return '$'+val(a,k)+r'\pm '+v(a.groupby('train')[k].mean().std())+'$'
def eff(l,r,k):
    z,lo,hi=ci(pair(l,r,k))
    return f'$'+f'{z:+.2f}\\ [{lo:.2f},{hi:.2f}]$'
def mode(a,m,b):return sub(a,model=m+('_'+b[0] if m in specials else ''),mode=b)
specials=('h1_cosy','syncrev','mappo_rev','heteromrta_norev','oracle_info_rl')
models=[S,U,H,'h1_cosy','syncrev','mappo_rev','heteromrta_norev',P,'voi','greedy','oracle_info_rl']
labs=['Strict (S)','Permissive (U)','Horizon only (H*)','H1-CoSy','Earlier actor','MAPPO-Rev','No revision','PCFA','VoI','Greedy','Privileged']
suites=[sub(family=f,p=p) for f,p in [('MA-AT',.45),('SA-AT',.45),('SA-BT',.45),('MA-AT',.65)]]
rows=[]
for m,lab in zip(models,labs):
    row=[lab]
    for a in suites:
        b=mode(a,m,'makespan')
        row.extend([val(mode(a,m,'horizon'),'wt'),val(b,'time'),ret(b)])
    if m in [H,P,'oracle_info_rl']:row[0]=r'\midrule '+lab
    rows.append(row)
for i in range(1,13):
    j=(min if i%3==2 else max)(range(len(rows)-1),key=lambda j:float(rows[j][i]))
    if len([r for r in rows[:-1] if r[i]==rows[j][i]])==1:rows[j][i]=r'\textbf{'+rows[j][i]+'}'
table('core',r'Work completed by 120\,s and full returns by 360\,s. Each group reports mean weighted throughput (WT), capped return time $Y$ in seconds and full return percentage $R$. Bold indicates a unique best displayed value among unprivileged methods.',r'& \multicolumn{3}{c}{MA-AT} & \multicolumn{3}{c}{SA-AT} & \multicolumn{3}{c}{SA-BT} & \multicolumn{3}{c}{Shift}\\\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}Policy'+r' & WT & $Y$ & $R$'*4,rows,r'S and U reuse weights across modes. H* is tested in Return without training for it. H1-CoSy, the earlier actor, MAPPO-Rev, No revision and the privileged reference use dedicated checkpoints for each mode. Classical methods have no training seeds.',gap=2)
a=sub(suites[0],mode='horizon')
rows=[]
for m,l in zip(['vsr_masked_h','vsr_obs_h','softpen_02_h','softpen_10_h','softpen_50_h',H,S,U],['Free, hidden','Free, observed','Penalty 0.2','Penalty 1','Penalty 5','Strict H*','Strict S','Permissive U']):
    z=sub(a,model=m)
    def ratio(k,t):return f'{z[k].sum():,}/{z[t].sum():,}'
    rows.append([l,ratio('stays','ready'),v(100*z.stays.sum()/z.ready.sum()),ratio('partial_stays','partial'),v(100*z.partial_stays.sum()/z.partial.sum()),sd(z,'wt')])
table('reserve','When do idle robots actually wait? Stochastic MA-AT, Horizon, 50 missions. Denominators count turns with at least one eligible task. Each column pair gives waits per opportunity and the corresponding percentage.',r'Policy & Ready & \% & Eligible but unready & \% & WT',rows,r'The first five policies use three seeds. H*, S and U use five. Counts pool turns. WT is the mean and sample standard deviation of seed means. Unready turns exclude forced inactivity without an eligible task.')
rows=[]
complexity=json.loads((args.data/'complexity.json').read_text())
for m,l in zip([U,'abl_no_edge_bias','abl_no_bidir_attn','abl_no_swiglu','abl_no_priv_critic','abl_no_aligned','cap_d64','cap_d256','cap_l1','cap_l3'],['Permissive U','No edge bias','No robot-to-task update','GELU','Local critic','Base reward','Width 64','Width 256','One layer','Three layers']):
    t=next(k for k in complexity if k['model']==m and k['n']==10)
    row=[l,f"{t['actor_parameters']:,}",v(t['actor_flops']/1e6)]
    for key,mode1 in [('wt','horizon'),('time','makespan')]:
        g=sub(suites[0],mode=mode1,train=[11,22,33])
        b=sub(g,model=m)
        row+=[val(b,key),eff(b,sub(g,model=U),key) if m!=U else 'Reference']
    rows.append(row)
table('ablate',r'What changes when a component is retrained or removed? All rows use the same three training seeds and 50 stochastic MA-AT missions. Differences are relative to U on those seeds. Brackets give paired 95\% mission intervals.',r'Actor or training change & Parameters & MFLOPs & WT & $\Delta$WT & $Y$ (s) & $\Delta Y$ (s)',rows,r'Operation counts use a $10\times20$ graph with two operations per multiply--accumulate. Edge removal also disables pointer edge scores. The directional ablation removes the task update that reads robot states. Width 64 uses four heads. GELU preserves parameter count.',gap=2)
names={S:'S',U:'U',P:'PCFA','h1_cosy_m':'H1-CoSy','syncrev_m':'Earlier'}
protocols={'passive':'Passive','pull':'Pull','bi':'Bilateral','pribi':'Priority bilateral','critical':'Critical / hard','softcritical':'Critical / soft','voi':'Value / soft','generic':'Severe / generic','severe':'Severe / soft','oracle':'Privileged','learned_soft':'Learned / soft','learned_hard':'Learned / hard'}
rows=[]
f=sub(suite='fusion',model=S)
for pr,lab in list(protocols.items())[:10]:
    a=sub(f,protocol=pr)
    rows.append([lab,val(a,'time'),ret(a),val(a,'contacts'),val(a,'sent'),f'{100*(a.sent==8).mean():.1f}' if a.budget.max() else '---',eff(a,sub(f,protocol='passive'),'time') if pr!='passive' else 'Reference'])
table('fusion',r'One scheduler, ten communication protocols. Strict policy on 100 missions, eight slots where enabled and 30\% radio silence. Time differences are relative to passive execution. Contacts and slots are per mission.',r'Protocol & $Y$ (s) & $R$ (\%) & Contacts & Slots & Exhausted (\%) & $\Delta Y$ (s)',rows)
rows=[]
for model,lab in names.items():
    g=sub(suite='payload',protocol='severe',model=model)
    a=sub(g,payload='full')
    rows.append([lab,val(a,'time'),eff(sub(g,payload='gate'),a,'time'),eff(sub(g,payload='eta'),a,'time'),val(a,'contacts'),val(sub(g,payload='eta'),'contacts')])
table('payload',r'Payload and receiver changes under a severe-only sender. Changes in capped time compare a restricted payload with the full report on the same missions. Record timing and subsequent traffic can change. The final columns count secondary contacts.',r'Scheduler & Full (s) & Gate only, $\Delta Y$ (s) & ETA only, $\Delta Y$ (s) & Full & ETA only',rows)
rows=[]
for m in [S,U,P]:
    a=sub(suite='shared',model=m,loss=0,noise=0)
    for pr in ['passive','critical','severe','generic','learned_soft']:
        g=sub(a,protocol=pr)
        if g.empty:continue
        h=sub(g,mode='horizon');r=sub(g,mode='makespan')
        rows.append([names[m] if pr=='passive' else '',protocols[pr],val(h,'wt'),val(h,'contacts'),val(r,'time'),ret(r),val(r,'contacts'),eff(r,sub(a,protocol='passive',mode='makespan'),'time') if pr!='passive' else 'Reference'])
        if pr=='passive' and m!=S:rows[-1][0]=r'\midrule '+names[m]
table('physics',r'Rigid-body simulation with shared gates. All available protocols at zero loss and unperturbed severity labels, 40 missions. Contacts count distinct subsequent robots per closure, summed over a mission. Time differences compare complete protocols with the same scheduler, eight slots versus zero for passive execution.',r' & & \multicolumn{2}{c}{Horizon} & \multicolumn{4}{c}{Return}\\\cmidrule(lr){3-4}\cmidrule(lr){5-8}Policy & Protocol & WT & Contacts & $Y$ (s) & $R$ (\%) & Contacts & $\Delta Y$ (s)',rows,gap=3)
rows=[]
for m,lab in zip(models,labs):
    row=[lab]
    for d in [sub(suite='standard',p=0),sub(suite='static')]:
        a=mode(d,m,'horizon');b=mode(d,m,'makespan')
        row.extend([val(a,'wt'),val(b,'time'),ret(b)] if len(a) and len(b) else ['---']*3)
    rows.append(row)
table('control',r'Controls without private disruptions in MA-AT (50 missions) and in rigid-body simulation with a fixed public map and local disruptions (20 missions). Dashes indicate untested combinations.',r' & \multicolumn{3}{c}{MA-AT, $p=0$} & \multicolumn{3}{c}{Fixed public map}\\Policy'+r' & WT & $Y$ (s) & $R$ (\%)'*2,rows)
rows=[]
for m,lab in [(S,'S'),(U,'U'),(H,'H*'),('h1_cosy_h','H1-CoSy'),('syncrev_h','Earlier'),(P,'PCFA'),('greedy','Greedy'),('voi','VoI')]:
    for r,label in [(None,'Full'),('cosy_rate','Rate'),('eta','Arrival')]:
        b=sub(suite='blind_scale',model=m,rank=r)
        if len(b):rows.append([lab,label if m in (U,S,H) else 'Default']+[val(sub(b,N=n),'wt') for n in [10,25,50,100,150]])
table('scale',r'Mean completions by 120\,s. The two shortlists retain up to 16 legal tasks when cropping is needed. No policy is retrained at a larger scale.',r'Policy & Input & $10\times20$ & $25\times50$ & $50\times150$ & $100\times300$ & $150\times500$',rows)
rows=[]
for t in sorted(json.loads((args.data/'analysis/latency_pooled.json').read_text()),key=lambda z:(z['n'],z['device'],z['interface'])):
    k=t['total_ms'];rows.append([f"{t['n']} by {t['m']}",'GPU' if 'cuda' in t['device'] else 'CPU',t['interface'],str(t['missions']),f"{k['calls']:,}",v(k['p50_ms']),v(k['p95_ms']),v(t['cosy_ms']['p50_ms'])])
table('latency',r'End-to-end decision latency for U, pooled over calls on each device. Times are milliseconds. Top-$K$ uses arrival ranking. The final column isolates the median native feature calculation.',r'Scale & Device & Interface & Runs & Calls & Median & 95th & Native',rows)
rows=[]
for pr,l in list(protocols.items())[:10]:
    row=[l]
    for m in names:
        a=sub(suite='fusion',model=m,protocol=pr)
        row.extend([val(a,'time'),val(a,'contacts')])
    rows.append(row)
table('grid',r'Protocol comparison on the same 100 missions. Each pair reports mean capped seconds and mean secondary contacts. The privileged reference can access hidden simulator information.',r'Protocol'+''.join(r' & \multicolumn{2}{c}{'+l+'}' for l in names.values())+r'\\ '+r'& $Y$ & Contacts '*5,rows,gap=2)
rows=[]
for m in [U,P]:
    for pr in ['severe','learned_hard','learned_soft']:
        t=sub(suite='budget',model=m,protocol=pr)
        rows.append([names[m],protocols[pr]]+[val(sub(t,budget=b),'time')+' / '+val(sub(t,budget=b),'sent') for b in [0,4,8,12,20]])
table('budget','Capped seconds / mean slots consumed at the assigned budget. Each learned sender is averaged over three gate seeds within each mission and controller seed.',r'Policy & Sender / receiver & 0 & 4 & 8 & 12 & 20',rows,gap=2)

rows=[]
for suite,key,lab in [('loss','loss','Packet loss'),('severity','noise','Label error'),('silence','silence','Silence')]:
    cases=sub(suite=suite,protocol='severe')
    for j,level in enumerate(sorted(cases[key].unique())):
        row=[lab if not j else '',f'{level*100:.0f}']
        for m in [S,U,P]:
            a=sub(cases,model=m,**{key:level})
            if suite=='silence' and m==S and level==.30:
                # No separate S silence sweep. This setting is shared with three other suites.
                assert a.empty
                a=sub(suite='fusion',model=S,protocol='severe')
                cols=['time','contacts','sent']
                def paired_rows(z):
                    assert (z.silence==.30).all() and (z.budget==8).all()
                    return z.set_index(['mission','train'])[cols].sort_index()
                for design in ('loss','severity'):
                    b=sub(suite=design,model=S,protocol='severe',loss=0,noise=0)
                    assert paired_rows(a).equals(paired_rows(b))
            if a.empty:
                assert suite=='silence' and m==S and level in (0,.60)
                row+=['---','---']
            else:
                assert a.mission.nunique()==100
                row+=[val(a,'time'),val(a,'contacts')]
        rows.append(row)
table('perturb',r'Severe alerts with SoftBayes under three separate perturbations. Each pair reports capped seconds and secondary contacts per corridor mission. The default is 30\% silence with no packet loss or label error. S reuses its default point in the silence rows. Dashes mark untested settings.',r' & & \multicolumn{2}{c}{S} & \multicolumn{2}{c}{U} & \multicolumn{2}{c}{PCFA}\\\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}Perturbation & Rate (\%) & $Y$ & Contacts & $Y$ & Contacts & $Y$ & Contacts',rows)
rows=[]
for j,(loss,noise) in enumerate([(0,0),(.1,0),(.2,0),(.3,0),(0,.2)]):
    row=[f'{loss*100:.0f}',f'{noise*100:.0f}']
    for protocol in ('severe','generic'):
        a=sub(suite='shared',model=U,protocol=protocol,loss=loss,noise=noise,mode='makespan')
        assert len(a)==200
        row+=[val(a,'time'),ret(a),f'{a.contacts.mean():.3f}']
    rows.append(row)
table('transfer',r'Shared gates in 3D. U in Return mode with the same severe sender, two receiver rules, 40 missions and five training seeds. Each triple reports capped seconds, full returns and secondary contacts.',r' & &\multicolumn{3}{c}{SoftBayes}&\multicolumn{3}{c}{Generic decay}\\\cmidrule(lr){3-5}\cmidrule(lr){6-8}Loss (\%) & Label error (\%) & $Y$ & $R$ (\%) & Contacts & $Y$ & $R$ (\%) & Contacts',rows)
