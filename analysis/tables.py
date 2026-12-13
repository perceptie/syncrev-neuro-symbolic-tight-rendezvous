"""Generate the manuscript's numerical tables from the public records."""
from paired import *
from contrasts import gaps, crossed, verify_keys
from replay_summary import load, summary
import json,argparse,sys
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
# Read the original deployment flags. This needs only the Python standard library.
sys.path.insert(0,str(args.data.resolve().parent/'code'/'experiments'))
from common_v3 import MODELS, env_flags
design=[]
for key,name in [(S,'S'),(U,'U'),(H,'H*'),('vsr_masked_h','Free, hidden'),
                 ('vsr_obs_h','Free, visible'),('softpen_50_h','Penalty'),
                 ('h1_cosy_h','H1-CoSy'),('syncrev_h','Base actor'),
                 ('mappo_rev_h','MAPPO-Rev'),('heteromrta_norev_h','No revision'),
                 ('oracle_info_rl_h','Privileged')]:
    cfg=env_flags(key)
    fit=MODELS[key][1]
    if fit=='horizon' and key.endswith('_h') and key[:-1]+'m' in MODELS:
        assert env_flags(key[:-1]+'m')==cfg
        fit='separate'
    if name=='Penalty':
        assert cfg==env_flags('softpen_02_h')==env_flags('softpen_10_h')
    reserve=cfg.get('reserve_graph',False)
    co=cfg.get('cosy',False)
    gate=cfg.get('team_gate')
    ready=('Visible' if cfg['complete_feature'] else 'Hidden') if reserve else 'Absent'
    wait='If none ready' if gate else ('Optional' if cfg.get('allow_voluntary_idle') else 'Never')
    dimensions='20 / '+('14' if reserve else '13') if co else '18 / 6'
    design.append([name,fit.capitalize(),dimensions,ready,wait,
                   'Ready' if gate=='strict' else 'Eligible',
                   'Yes' if cfg.get('deadline') else 'No',
                   'Yes' if cfg.get('allow_revision',True) and cfg.get('use_open_cap',True) else 'No'])
table('settings',r'Learned dispatchers in the private-delay tests. The wait and destination columns apply to ordinary idle turns with eligible work, before optional input reduction.',
    r'Actor & Training & Inputs & Readiness & Wait & If ready & Screen & Recovery',
    design,r'Separate denotes one actor per work order. Inputs give robot and robot--task edge dimensions. The fifth and sixth columns specify when waiting is allowed and the real choices when a team can form. Otherwise every eligible destination remains legal. Screen denotes the Horizon completion check. All three penalties share these execution settings. Only the privileged actor observes hidden delays at deployment.',align='llllllll',gap=3)
specials=('h1_cosy','syncrev','mappo_rev','heteromrta_norev','oracle_info_rl')
models=[S,U,H,'h1_cosy','syncrev','mappo_rev','heteromrta_norev',P,'voi','greedy','oracle_info_rl']
labs=['Strict (S)','Permissive (U)','Specialist (H*)','H1-CoSy','Base actor','MAPPO-Rev','No revision','PCFA','VoI','Greedy','Privileged']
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
table('core',r'Stochastic rendezvous benchmarks. Each group gives throughput (WT) at 120\,s, mean capped time $Y$ in seconds and returns by 360\,s ($R$, \%). Bold indicates the unique best rounded entry among methods without privileged observations.',r'& \multicolumn{3}{c}{MA-AT} & \multicolumn{3}{c}{SA-AT} & \multicolumn{3}{c}{SA-BT} & \multicolumn{3}{c}{Shift}\\\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}Policy'+r' & WT & $Y$ & $R$'*4,rows,r'S and U reuse weights across modes. H* is tested in Return without training for it. H1-CoSy, the base actor, MAPPO-Rev, No revision and the privileged reference use dedicated checkpoints for each mode. Classical methods have no training seeds.',gap=2)
a=sub(suites[0],mode='horizon')
rows=[]
for m,l in zip(['h1_cosy_h','vsr_masked_h','vsr_obs_h','softpen_02_h','softpen_10_h','softpen_50_h',H,S,U],['H1-CoSy','Free, bit hidden','Free, bit visible','Penalty 0.2','Penalty 1','Penalty 5','Strict H*','Strict S','Permissive U']):
    z=sub(a,model=m)
    def ratio(k,t):return f'{z[k].sum():,}/{z[t].sum():,}'
    rows.append([l,ratio('stays','ready'),v(100*z.stays.sum()/z.ready.sum()),ratio('partial_stays','partial'),v(100*z.partial_stays.sum()/z.partial.sum()),v((z.idle*z.time/100).mean()),val(z,'awt'),sd(z,'wt')])
table('reserve','Voluntary waiting by coalition readiness in MA-AT (Horizon, $p=0.45$, 50 missions). Counts give waits over eligible idle turns in each stratum.',r'Policy & Ready & \% & No ready task & \% & Idle (s) & On site (s) & WT',rows,r'Free and penalty policies use three fits, the others five. Idle and on-site times are cumulative means per robot. WT gives the mean and sample standard deviation across seed means.')
rows=[]
complexity=json.loads((args.data/'complexity.json').read_text())
for m,l in zip([U,'abl_no_edge_bias','abl_no_bidir_attn','abl_no_swiglu','abl_no_priv_critic','abl_no_aligned','cap_d64','cap_d256','cap_l1','cap_l3'],['Permissive U','No edge bias','No task readout of robots','GELU','Local critic','Base reward','Width 64','Width 256','One layer','Three layers']):
    t=next(k for k in complexity if k['model']==m and k['n']==10)
    row=[l,f"{t['actor_parameters']:,}",v(t['actor_flops']/1e6)]
    for key,mode1 in [('wt','horizon'),('time','makespan')]:
        g=sub(suites[0],mode=mode1,train=[11,22,33])
        b=sub(g,model=m)
        row+=[val(b,key),eff(b,sub(g,model=U),key) if m!=U else 'Reference']
    rows.append(row)
table('ablate',r'Retrained variants of U on 50 stochastic MA-AT missions. Differences use the same three fitted seeds throughout. The counts refer to trainable actor parameters. Brackets give paired 95\% mission intervals.',r'Actor or training change & Parameters & MFLOPs & WT & $\Delta$WT & $Y$ (s) & $\Delta Y$ (s)',rows,r'We count millions of floating-point operations (MFLOPs) on a $10\times20$ graph, with two operations per multiply--accumulate in dense layers, attention products and pointer dot products. We exclude masks, normalization and nonlinearities. Edge removal also disables pointer edge scores. The directional ablation removes the task update that reads robot states. Width 64 uses four heads. The Gaussian error linear unit (GELU) uses a learned input scale.',gap=2)
names={S:'S',U:'U',P:'PCFA','h1_cosy_m':'H1-CoSy','syncrev_m':'Base actor'}
protocols={'passive':'Passive','pull':'Pull','bi':'Bilateral','pribi':'Priority bilateral','critical':'Critical / hard','softcritical':'Critical / soft','voi':'Value / soft','generic':'Severe / generic','severe':'Severe / soft','oracle':'Privileged','learned_soft':'Learned / soft','learned_hard':'Learned / hard'}
rows=[]
f=sub(suite='fusion',model=S)
for pr,lab in list(protocols.items())[:10]:
    a=sub(f,protocol=pr)
    rows.append([lab,val(a,'time'),ret(a),val(a,'contacts'),val(a,'sent'),f'{100*(a.sent==8).mean():.1f}' if a.budget.max() else '---',eff(a,sub(f,protocol='passive'),'time') if pr!='passive' else 'Reference'])
table('fusion',r'Shared corridors with S (100 missions, 30\% sender silence). Differences compare complete protocols with passive execution. Priority bilateral allows substitution on reply. Contacts and slots are mission means. Exhaustion means all eight slots were spent.',r'Protocol & $Y$ (s) & $R$ (\%) & Contacts & Slots & Exhausted (\%) & $\Delta Y$ (s)',rows)
rows=[]
for model,lab in names.items():
    g=sub(suite='payload',protocol='severe',model=model)
    a=sub(g,payload='full')
    rows.append([lab,val(a,'time'),eff(sub(g,payload='gate'),a,'time'),eff(sub(g,payload='eta'),a,'time'),val(a,'sent'),val(sub(g,payload='gate'),'sent'),val(sub(g,payload='eta'),'sent')])
table('payload',r'Information retained by the receiver under severe-only transmission. The two paired contrasts use the full report as reference. The last three columns measure mean slots used by the resulting protocols.',r'Scheduler & Full (s) & Gate only, $\Delta Y$ (s) & ETA only, $\Delta Y$ (s) & Full & Gate & ETA',rows,gap=2)
rows=[]
for m in [S,U,P]:
    a=sub(suite='shared',model=m,loss=0,noise=0)
    for pr in ['passive','critical','severe','generic','learned_soft']:
        g=sub(a,protocol=pr)
        if g.empty:continue
        h=sub(g,mode='horizon');r=sub(g,mode='makespan')
        rows.append([names[m] if pr=='passive' else '',protocols[pr],val(h,'wt'),f'{h.contacts.mean():.3f}',val(r,'time'),ret(r),f'{r.contacts.mean():.3f}',eff(r,sub(a,protocol='passive',mode='makespan'),'time') if pr!='passive' else 'Reference'])
        if pr=='passive' and m!=S:rows[-1][0]=r'\midrule '+names[m]
table('physics',r'Shared gates in rigid-body simulation (40 missions, no packet loss or label errors). Contacts sum subsequent robots per closure, counting each once. Differences compare each complete protocol with passive execution for that scheduler. Learned / soft averages three sender fits per mission and scheduler fit.',r' & & \multicolumn{2}{c}{Horizon} & \multicolumn{4}{c}{Return}\\\cmidrule(lr){3-4}\cmidrule(lr){5-8}Policy & Protocol & WT & Contacts & $Y$ (s) & $R$ (\%) & Contacts & $\Delta Y$ (s)',rows,gap=3)
rows=[]
for m,lab in zip(models,labs):
    row=[lab]
    for d in [sub(suite='standard',p=0),sub(suite='static')]:
        a=mode(d,m,'horizon');b=mode(d,m,'makespan')
        row.extend([val(a,'wt'),val(b,'time'),ret(b)] if len(a) and len(b) else ['---']*3)
    rows.append(row)
table('control',r'Controls on 50 undisturbed MA-AT missions and 20 PyBullet missions in two fixed layouts with local barriers and a speed restriction. Dashes denote settings outside the comparison.',r' & \multicolumn{3}{c}{MA-AT, $p=0$} & \multicolumn{3}{c}{Fixed layouts}\\Policy'+r' & WT & $Y$ (s) & $R$ (\%)'*2,rows)
rows=[]
for m,lab in [(S,'S'),(U,'U'),(H,'H*'),('h1_cosy_h','H1-CoSy'),('syncrev_h','Base actor'),(P,'PCFA'),('greedy','Greedy'),('voi','VoI')]:
    for r,label in [(None,'Full'),('cosy_rate','Rate'),('eta','ETA')]:
        b=sub(suite='blind_scale',model=m,rank=r)
        if len(b):rows.append([lab,label if m in (U,S,H) else 'Default']+[val(sub(b,N=n),'wt') for n in [10,25,50,100,150]]+[val(sub(b,N=150),'awt')])
table('scale',r'Mean completions by 120\,s at five scales with fixed weights. Wait gives on-site seconds per robot at $150\times500$. At this scale U used the graphics processing unit (GPU) for Full and the central processing unit (CPU) for both shortlists. S and H* used the CPU for all three inputs.',r'Policy & Input & $10\times20$ & $25\times50$ & $50\times150$ & $100\times300$ & $150\times500$ & Wait',rows)
rows=[]
timings=json.loads((args.data/'analysis/latency_pooled.json').read_text())
for n,m,q in sorted(set((z['n'],z['m'],z['interface']) for z in timings)):
    pair_time=sorted([t for t in timings if (t['n'],t['m'],t['interface'])==(n,m,q)],key=lambda t:t['device'])
    a,b=pair_time
    assert a['device']=='cpu' and 'cuda' in b['device'] and a['missions']==b['missions']
    row=[f'${n}'+r'\times'+str(m)+'$',q,str(a['missions'])]
    for t in pair_time:
        k=t['total_ms']
        row.extend([f"{k['calls']:,}",v(k['p50_ms']),v(k['p95_ms']),v(t['cosy_ms']['p50_ms'])])
    rows.append(row)
table('latency',r'Evaluation time for U (ms) on the central processing unit (CPU) and graphics processing unit (GPU), pooling action calls and diagnostic re-evaluations. Top-$K$ uses ETA. Native gives median prospective feature time, counting skips as zero.',r' & & & \multicolumn{4}{c}{CPU} & \multicolumn{4}{c}{GPU}\\\cmidrule(lr){4-7}\cmidrule(lr){8-11}Scale & Input & Runs'+r' & Calls & Median & 95th & Native'*2,rows,gap=2)
rows=[]
for pr,l in list(protocols.items())[:10]:
    row=[l]
    for m in names:
        a=sub(suite='fusion',model=m,protocol=pr)
        row.extend([val(a,'time'),val(a,'contacts')])
    rows.append(row)
table('grid',r'The same 100 corridor missions under five schedulers. Each column pair gives mean capped seconds and mean secondary contacts. Priority bilateral can dispatch a substitute upon receiving a reply. Only the final row has privileged gate information.',r'Protocol'+''.join(r' & \multicolumn{2}{c}{'+l+'}' for l in names.values())+r'\\ '+r'& $Y$ & Contacts '*5,rows,gap=2)
rows=[]
for m in [U,P]:
    for pr in ['severe','learned_hard','learned_soft']:
        t=sub(suite='budget',model=m,protocol=pr)
        rows.append([names[m],protocols[pr]]+[val(sub(t,budget=b),'time')+' / '+val(sub(t,budget=b),'sent') for b in [0,4,8,12,20]])
table('budget','Communication budgets in shared corridors. Entries give capped seconds / slots used, averaging learned policies over three sender fits for each mission and scheduler seed.',r'Policy & Sender / receiver & 0 & 4 & 8 & 12 & 20',rows,gap=2)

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
table('perturb',r'One-factor sweeps in the kinematic corridors. The reference protocol uses severe alerts, SoftBayes, 30\% silence and no loss or label errors. Entries give capped seconds and contacts. S reuses the reference in the silence block. Dashes mark untested settings.',r' & & \multicolumn{2}{c}{S} & \multicolumn{2}{c}{U} & \multicolumn{2}{c}{PCFA}\\\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}Perturbation & Rate (\%) & $Y$ & Contacts & $Y$ & Contacts & $Y$ & Contacts',rows)
rows=[]
for j,(loss,noise) in enumerate([(0,0),(.1,0),(.2,0),(.3,0),(0,.2)]):
    row=[f'{loss*100:.0f}',f'{noise*100:.0f}']
    for protocol in ('severe','generic'):
        a=sub(suite='shared',model=U,protocol=protocol,loss=loss,noise=noise,mode='makespan')
        assert len(a)==200
        row+=[val(a,'time'),ret(a),f'{a.contacts.mean():.3f}']
    rows.append(row)
table('transfer',r'Receiver sensitivity in PyBullet. Each triple reports capped seconds, return percentage and secondary contacts under U with severe alerts (40 missions, five fits).',r' & &\multicolumn{3}{c}{SoftBayes}&\multicolumn{3}{c}{Generic decay}\\\cmidrule(lr){3-5}\cmidrule(lr){6-8}Loss (\%) & Label error (\%) & $Y$ & $R$ (\%) & Contacts & $Y$ & $R$ (\%) & Contacts',rows)

# Additional diagnostics. The disruption contrast uses the same underlying task draws.
assert verify_keys()==610
rows=[]
def limits(z):
    return f'$[{z[0]:.2f},{z[1]:.2f}]$'
for ref,label in ((P,'PCFA'),('voi','VoI'),('greedy','Greedy'),(U,'U'),(H,'H*'),
                  ('h1_cosy_m','H1-CoSy'),('syncrev_m','Base actor'),
                  ('mappo_rev_m','MAPPO-Rev'),('heteromrta_norev_m','No revision')):
    a,b=gaps(S,ref)
    z=ci((b-a).mean(axis=1))
    rows.append([label,*[f'${d.mean():+.2f}$' for d in (a,b,b-a)],limits(z[1:]),limits(crossed(b-a))])
table('contrast',r'Effect of introducing private delays on the time gap between S and each comparator. Gaps are S minus comparator in seconds. $D$ subtracts the undisturbed gap from the disrupted gap within each of 50 matched MA-AT missions. Both intervals refer to $D$.',r'Comparator & $p=0$ & $p=0.45$ & $D$ & Missions & Missions and seeds',rows)

from certify import verify
d,_,_=verify(HERE/"replay.csv.gz")
rows=[]
for rank in ('eta','cosy_rate'):
    for name,label in ((S,'S'),(U,'U'),(H,'H*')):
        q=d[(d.N==150)&(d.policy==name)&(d['rank']==rank)]
        r=summary(q,['policy']).iloc[0]
        rows.append([label,'ETA' if rank=='eta' else 'Rate',*[str(int(r[k])) for k in ('drop','switch','same','rescore')],str(int(q.safe.sum())),*[f'{r[k]:.3f}' for k in ('cut','context','total')]])
table('replay',r'Initial ledgers at $150\times500$. Each row pools 20 missions, eight focal observations per mission and five fits (800 comparisons). The final three means are in nats. All comparisons here require cropping.',r'Actor & Rank & Excluded & Switched & Same & Reranked & Certified & Truncation & Context & Total',rows,r'Excluded, switched and same partition the full-graph choices. Reranked compares the two ways of scoring the retained set, including cases in which the full winner was excluded. Certified counts choices proven invariant relative to the restricted scores by the top-two bound.',gap=2)

rows=[]
deletions=pd.read_csv(HERE/'deletions.csv.gz')
for name in (U,P):
    for pr in ('severe','voi'):
        g=sub(deletions,model=name,protocol=pr)
        delta=g.groupby('mission')[['contacts','time']].sum().reindex(range(300001,300101),fill_value=0)
        den=g.groupby('mission').size().reindex(delta.index,fill_value=0)
        def deleted(k):
            m,l,h=ci(delta[k],den)
            return f'${m:+.2f}\\ [{l:.2f},{h:.2f}]$'
        rows.append([names[name], 'Severe' if pr=='severe' else 'Value',f'{len(g):,}',deleted('contacts'),deleted('time')])
assert sum(int(row[2].replace(',','')) for row in rows)==len(deletions)
table('deletion',r'Deletion of one delivered message with its slot already spent. Each contrast is deletion minus reference per removed message. Intervals resample missions with all their deletions.',r'Actor & Sender & Messages & Secondary contacts & Capped time (s)',rows)
rows=[]
stress=json.loads((args.data/'stress/stress_960.json').read_text())
for regime,setting,label,cap in [
    ('private_delay','horizon','Private, Horizon',120),('private_delay','makespan','Private, Return',5000),
    ('permanent_faults',1,'One failure',5000),('permanent_faults',2,'Two failures',5000),
    ('dynamic_bridges','rooms','Bridge, rooms',2500),('dynamic_bridges','aisles','Bridge, aisles',2500)]:
    g=[t for t in stress if t['regime']==regime and (t['option'][0] if regime=='private_delay' else t['option'])==setting]
    assert len(g)==(240 if regime=='private_delay' else 120)
    w=[t['makespan'] for t in g]
    rows.append([label,str(len(g)),str(cap),str(sum(t['completed_tasks']<t['total_tasks'] for t in g)),
                 '---' if setting=='horizon' else str(sum(t['success'] and not t['timeout'] for t in g)),
                 f'{np.min(w):.2f}', f'{np.max(w):.2f}', f"{sum(t['bridge_retries'] for t in g):,}" if regime=='dynamic_bridges' else '---'])
table('stress',r'Forced recovery tests. Unfinished counts runs with outstanding tasks at termination. Times in seconds include the fixed Horizon endpoint. Only Return requires the fleet to reach the depot.',r'Setting & Runs & Cap & Unfinished & Returned & Minimum & Maximum & Retries',rows)
