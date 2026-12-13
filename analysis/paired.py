"""Recompute mission-level contrasts. Run from any directory, Python 3.11+, numpy and pandas."""
from pathlib import Path
import pandas as pd
import numpy as np
from functools import lru_cache

HERE=Path(__file__).resolve().parent
U,S,H,P='tgsr_mixed','tgsr_mixed_strict','tgsr_strict_h','pcfa'
x=pd.read_csv(HERE/'missions.csv.gz',low_memory=False)
assert len(x)==46190+120300+9400
def sub(d=x,**kw):
    for k,v in kw.items():
        if v is None:d=d[d[k].isna()]
        elif isinstance(v,(list,tuple)):d=d[d[k].isin(v)]
        else:d=d[d[k]==v]
    return d
def avg(d,metric):
    assert len(d) and d.groupby('mission').size().nunique()==1
    assert not d.duplicated(['mission','train','gate']).any()
    assert d[metric].notna().all()
    return d.groupby('mission')[metric].mean()
def pair(a,b,metric):
    l,r=avg(a,metric),avg(b,metric)
    assert l.index.equals(r.index)
    return l-r
@lru_cache(None)
def weights(n):
    rng=np.random.default_rng(271828)
    return rng.multinomial(n,np.full(n,1/n),size=100000).astype(float)
def ci(delta,den=None):
    w=weights(len(delta))
    d=np.asarray(delta)
    if den is None:den=np.ones(len(delta))
    return np.r_[d.sum()/sum(den),np.percentile((w@d)/(w@den),[2.5,97.5])]
def report():
    def fmt(z):
        return ' '.join('%+.2f'%a for a in z)
    def line(name,l,r,k):
        v=pair(l,r,k)
        print(name,k,fmt(ci(v)),'neg/equal/pos',sum(v<0),sum(v==0),sum(v>0))
    for suite,fam,p in [('standard','MA-AT',.45),('standard','SA-AT',.45),('standard','SA-BT',.45),('hard_shift','MA-AT',.65),('standard','MA-AT',0)]:
        a=sub(suite=suite,family=fam,p=p,mode='makespan')
        for j in [U,P,'h1_cosy_m','voi']:
            line(suite+fam+str(p)+' S - '+j,sub(a,model=S),sub(a,model=j),'time')
        print('S - U by seed',pairbyseed(a,S,U,'time'))
    for m in (U,S,H):
        b=sub(suite='blind_scale',model=m,N=150)
        for r in [None,'cosy_rate']:
            line(m+' ETA - '+str(r),sub(b,rank='eta'),sub(b,rank=r),'wt')
        line(m+' ETA - PCFA',sub(b,rank='eta'),sub(suite='blind_scale',model=P,N=150),'wt')
    for m in (S,U,'h1_cosy_m','syncrev_m',P):
        a=sub(suite='fusion',model=m)
        v=sub(a,protocol='severe')
        p=sub(a,protocol='passive')
        for k in ['time','contacts','success']:
            line(m+' severe - passive',v,p,k)
        for ref in ['critical','softcritical','generic']:
            line(m+' severe - '+ref,v,sub(a,protocol=ref),'time')
        line(m+' softcritical - critical',sub(a,protocol='softcritical'),sub(a,protocol='critical'),'time')
        for layout in ['rooms','aisles']:
            line(m+' '+layout,sub(v,layout=layout),sub(p,layout=layout),'time')
        raw=matched(v,p)
        print(m,'joint',raw.groupby(['success_v','success_p']).dt.agg(['size','mean','sum']).round(3).to_dict())
        print('Fewer contacts but no time saved',sum((raw.dc<0)&(raw.dt>=0)),sum(raw.dc<0))
    d=pd.read_csv(HERE/'deletions.csv.gz')
    for (m,p),g in d.groupby(['model','protocol']):
        z=g.groupby('mission')[['contacts','time']].sum().reindex(range(300001,300101),fill_value=0)
        den=g.groupby('mission').size().reindex(z.index,fill_value=0)
        print(m,p,len(g),fmt(ci(z.contacts,den)),fmt(ci(z.time,den)))
    a=sub(suite='shared',loss=0,noise=0)
    for m in [U,S,P]:
        for mode,k in [('horizon','wt'),('makespan','time')]:
            c=sub(a,model=m,mode=mode)
            for key in [k,'contacts']:
                line(m+' '+mode,sub(c,protocol='severe'),sub(c,protocol='passive'),key)
def matched(v,p):
    z=v.merge(p,on=['mission','train'],suffixes=('_v','_p'),validate='1:1')
    assert len(z)==len(v)==len(p)
    return z.assign(dt=z.time_v-z.time_p,dc=z.contacts_v-z.contacts_p)
def pairbyseed(a,m1,m2,k):
    return (sub(a,model=m1).groupby('train')[k].mean()-sub(a,model=m2).groupby('train')[k].mean()).round(2).to_list()
if __name__=='__main__':report()
