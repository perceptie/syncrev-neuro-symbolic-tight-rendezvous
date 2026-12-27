"""Reproduce the denominators in the main text, separate from the effect tables."""
from paired import H,S,U,sub,matched,x,HERE
import json,argparse
from pathlib import Path
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--data',type=Path,default=HERE.parent/'data')
blocks=json.loads((parser.parse_args().data/'analysis/training_block_summary.json').read_text())
strong='softpen_50_h'
for models in ((strong,),(U,S,H)):
    print(*models)
    rows=[b for run in blocks if run['model'] in models for b in run['blocks']]
    for label,group in [('full training',rows),('last block',[b for b in rows if b['last_update']==240])]:
        print(label,'ready waits / turns',sum(b['ready_stay'] for b in group),sum(b['ready_turns'] for b in group))
    z=sub(suite=['standard','hard_shift'],mode='horizon',p=[.45,.65],model=list(models))
    print(z.groupby(['family','p'])[['stays','ready']].sum().astype(int))
    print('four suites',z[['stays','ready']].sum().astype(int).to_dict())
for m in (S,U,H):
    a=sub(suite='blind_scale',model=m,N=150)
    print(m,'scale, means by training seed')
    print(a.groupby(['train','rank'],dropna=False).wt.mean().unstack().round(3))
for m in (S,U):
    z=sub(suite='payload',model=m,protocol='severe')
    print(m,'severe sender, payload protocol means')
    print(z.groupby('payload')[['time','sent','contacts']].mean().round(4))
    z=sub(suite='shared',model=m,loss=0,noise=0)
    q=z.groupby(['mode','protocol']).contacts.mean().unstack()
    print(m,'3D contact reductions (%)',(100*(1-q.severe/q.passive)).round(4).to_dict())
z=sub(suite='fusion',model=S)
a=matched(sub(z,protocol='severe'),sub(z,protocol='passive'))
m=a.groupby('mission')[['dt','dc']].mean()
print('S missions, negative / zero / positive changes')
print('time',(m.dt<0).sum(),(m.dt==0).sum(),(m.dt>0).sum())
print('contacts',(m.dc<0).sum(),(m.dc==0).sum(),(m.dc>0).sum())
print('S contributions to overall mean saving (s)')
g=a.groupby(['success_v','success_p']).dt.agg(['size','sum'])
g['saving']=-g['sum']/len(a)
print(g.round(6))
assert abs(g.saving.sum()+a.dt.mean())<1e-10

print('Zero sends in severe arm of S corridor pairs',int((a.sent_v==0).sum()),'of',len(a))
print('Rigid-body pairs. Group sums divided by all pairs. Post-run grouping, descriptive only.')
for model in (S,U,'pcfa'):
    for mode,key in [('horizon','wt'),('makespan','time')]:
        z=sub(suite='shared',mode=mode,model=model,loss=0,noise=0)
        # PCFA has one record per mission in each arm and no fitted seed.
        a=matched(sub(z,protocol='severe'),sub(z,protocol='passive'))
        assert a.sent_v.notna().all() and (a.sent_p==0).all()
        no=(a.sent_v==0)
        diff=a[key+'_v']-a[key+'_p']
        print(model,mode,'pairs',len(a),'zero sends',int(no.sum()),'unequal outcomes',int((diff[no]!=0).sum()),
              'total / no-send / sent',*(round(float(d.sum()/len(a)),6) for d in (diff,diff[no],diff[~no])))

print('Complete budget sweep. Mean capped return (s), including all seven protocols.')
for model in (U,'pcfa'):
    b=sub(suite='budget',model=model)
    assert not b.duplicated(['mission','train','gate','protocol','budget']).any()
    by_fit=b.groupby(['protocol','budget','mission','train'],dropna=False)
    for pr in b.protocol.unique():
        assert by_fit.size().loc[pr].eq(3 if pr.startswith('learned_') else 1).all()
    by_mission=by_fit.time.mean().groupby(level=[0,1,2]).mean()
    summaries=by_mission.groupby(level=[0,1])
    assert summaries.size().eq(100).all()
    results=summaries.mean().unstack('budget')
    assert results.shape==(7,5)
    print(model)
    print(results.round(4).to_string())
